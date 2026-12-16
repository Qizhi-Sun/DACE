"""History-dependent selection from a library of offline-evaluated poker mixtures."""
import json
from pathlib import Path

import numpy as np
import torch

from dace.context import OnlineAgent, load_context
from dace.engine import Game, load_policy
from dace.experiment import file_hash, config, stream
from dace.lp import padded_anchor


def screen_options(sampler, actors, risks, anchor, solutions, target_ids, sigma, hp, seed):
    """Calibrate each final LP mixture, then check it on a separate draw against all Q."""
    base = padded_anchor(anchor, len(actors))
    options, audit = [base], []

    def measure(mix, stage, n, k):
        rows = []
        for rival in risks:
            key = stream(seed, 'screen', stage, k, rival.policy_id)
            ref = sampler.draw(actors, base, rival, key, n)
            alt = sampler.draw(actors, mix, rival, key, n)
            diff = ref - alt
            rows.append([float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(n))])
        upper = max(mean + hp['margin_se'] * se for mean, se in rows)
        return dict(upper=upper, columns=rows)

    for k, (target, sol) in enumerate(zip(target_ids, solutions, strict=True)):
        calibration = measure(sol.x, 'calibration', hp['calibration_hands'], k)
        upper = calibration['upper']
        share = 1. if upper <= sigma else .9 * sigma / upper
        candidate = (1. - share) * base + share * sol.x
        check = measure(candidate, 'audit', hp['audit_hands'], k)
        idx = None
        if share >= hp['min_share'] and check['upper'] <= sigma:
            idx = next((i for i, row in enumerate(options)
                        if np.allclose(candidate, row, atol=1e-10, rtol=0)), len(options))
            if idx == len(options):
                options.append(candidate)
        audit.append(dict(target=target, x=sol.x.tolist(), share=share, calibration=calibration,
                          audit=check, option=idx))
    return dict(sigma=sigma, options=np.asarray(options).tolist(), candidates=audit)


class CandidateAgent(OnlineAgent):
    """Use the trained history encoder and one dot product per candidate."""

    def __init__(self, actors, model, library, rng):
        self.actors = actors
        self.n = len(actors)
        if library['actor_ids'] != [actor.policy_id for actor in actors]:
            raise ValueError('Candidate library and loaded actor order differ')
        self.weights = np.asarray(library['weights'], dtype=float)
        self.worst_returns = np.asarray(library['worst_returns'], dtype=float)
        self.baseline_worst = float(library['baseline_worst'])
        self.extra = float(library['extra'])
        if (self.weights.ndim != 2 or self.weights.shape[1] != self.n or not len(self.weights)
                or not np.isfinite(self.weights).all() or self.weights.min() < 0
                or not np.allclose(self.weights.sum(axis=1), 1., atol=1e-9, rtol=0)):
            raise ValueError('Invalid candidate probability vectors')
        if (self.worst_returns.shape != (len(self.weights),) or not np.isfinite(self.worst_returns).all()
                or not np.isfinite(self.extra) or self.extra < 0 or not np.isfinite(self.baseline_worst)
                or self.worst_returns[0] != self.baseline_worst
                or self.worst_returns.min() < self.baseline_worst-self.extra):
            raise ValueError('Invalid candidate best-response audit')
        self.weights.setflags(write=False)
        self.x_nash = self.weights[0]
        self.model = model
        self.rng = rng
        self.mode = 'lp'  # Reuse the trained agent's first-hand and history-update protocol.
        self.reset()

    def reset(self):
        super().reset()
        self.candidate_index = 0

    def _predicted(self):
        estimates = [member.predict(state)[0] for member, state in zip(self.model, self.z)]
        self.prediction = torch.stack(estimates).mean(dim=0).cpu().numpy()
        self.candidate_index = int(np.argmax(self.weights @ self.prediction))
        return self.weights[self.candidate_index]


def load_candidate_agent(run_path, library_path, *, device='cpu', rng=None):
    """Load the frozen actors, history predictor and candidate table (no offline payoff matrices)."""
    run = Path(run_path)
    library = json.loads(Path(library_path).read_text())
    checkpoint = run/'checkpoints'/f"{library['version']:04d}.json"
    cfg_path = run/'config_resolved.yaml'
    if (library['format_version'] != 1 or file_hash(checkpoint) != library['checkpoint_sha256']
            or file_hash(run/'context.pt') != library['context_sha256']
            or file_hash(cfg_path) != library['config_sha256']):
        raise ValueError('Candidate library belongs to a different training run')
    snapshot = json.loads(checkpoint.read_text())
    if library['actor_ids'] != snapshot['P']:
        raise ValueError('Candidate library and frozen checkpoint actor order differ')
    actors = []
    for name, digest in zip(library['actor_ids'], library['actor_hashes'], strict=True):
        record = snapshot['registry'][name]
        path = run/record['path']
        if record['sha256'] != digest or file_hash(path) != digest:
            raise ValueError(f'Actor checksum mismatch: {name}')
        actors.append(load_policy(path))
    cfg = config(cfg_path)
    game = Game(cfg['game'], cfg['game_params'])
    model = load_context(game, actors, dict(cfg, device=device), run)
    return CandidateAgent(actors, model, library, rng if rng is not None else np.random.default_rng())
