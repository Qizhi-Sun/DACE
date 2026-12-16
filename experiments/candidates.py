"""Generate safe response mixtures offline from training tasks and audit them in the full poker game."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from dace.engine import Game, load_policy
from dace.context import load_context
from dace.deployment import EpisodeAgent
from dace.experiment import config, file_hash, json_file, require_final
from dace.lp import nash
from dace.poker import ActorPolicy, audited_worst, sequence_payoffs
from dace.checkpoints import load_population


class CandidateAgent(EpisodeAgent):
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
        self.mode = 'candidate'
        self.reset()

    def reset(self):
        super().reset()
        self.candidate_index = 0

    def _mixture(self):
        if self.steps == 0:
            return self.x_nash.copy()
        self.predict()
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


def fit_candidates(game, actors, gains, flow, matrix, rewards, reference, epsilon, extra, targets, wrappers):
    x_nash, _, restricted_value = nash(matrix)
    baseline = audited_worst(game, wrappers, x_nash)
    requested_floor = baseline-extra
    pool_floor = min(reference, restricted_value)-epsilon
    F, f = flow
    n, m = len(actors), len(f)
    over_sequences = hstack([-csr_matrix(gains), csr_matrix(F.T)])
    inequalities = vstack([over_sequences, csr_matrix(np.r_[np.zeros(n), -f]),
                           hstack([-csr_matrix(matrix.T), csr_matrix((matrix.shape[1], m))])])
    # f @ u lower-bounds the payoff against every opponent realization plan if F.T @ u <= G @ x.
    rhs = np.r_[np.zeros(gains.shape[0]), -requested_floor, np.full(matrix.shape[1], -pool_floor)]
    interior_rhs = rhs.copy()
    interior_rhs[gains.shape[0]] -= 1e-8
    equalities = [np.r_[np.ones(n), np.zeros(m)]]
    bounds = [(0, None)]*n + [(None, None)]*m
    options = {'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9}
    objectives = [(target.policy_id, reward) for target, reward in zip(targets, rewards.T)]
    objectives.append(('mean_training_target', rewards.mean(axis=1)))
    weights = [x_nash]
    worst = [baseline]
    ids = ['pool_nash']
    rejected = []
    for name, reward in objectives:
        for limits in (interior_rhs, rhs):
            solved = linprog(np.r_[-reward, np.zeros(m)], A_ub=inequalities, b_ub=limits,
                             A_eq=equalities, b_eq=[1.], bounds=bounds, method='highs', options=options)
            if solved.status != 2:
                break
        if not solved.success:
            raise ArithmeticError(solved.message)
        x = np.maximum(solved.x[:n], 0.)
        x /= x.sum()
        exact = audited_worst(game, wrappers, x)
        if exact < requested_floor or min(x @ matrix) < pool_floor-1e-8:
            rejected.append(name)
            continue
        weights.append(x)
        worst.append(exact)
        ids.append(name)
    return dict(weights=np.stack(weights).tolist(), worst_returns=worst, baseline_worst=baseline,
                extra=extra, target_ids=ids, rejected=rejected, pool_floor=pool_floor,
                pool_epsilon=epsilon, game_value=reference)


def train(run, output, budgets, epsilon):
    cfg_path = run/'config_resolved.yaml'
    cfg = config(cfg_path)
    if cfg['game'] not in ('leduc_poker', 'kuhn_poker') or cfg['method'] != 'dace':
        raise ValueError('Offline poker response libraries require a completed DACE poker run')
    if not all(np.isfinite(x) and x >= 0 for x in (*budgets, epsilon)):
        raise ValueError('Use finite nonnegative risk budgets')
    snapshot = require_final(run, cfg)
    version = snapshot['version']
    P, Q, targets, matrix, rewards, reference = load_population(run, version)
    game = Game(cfg['game'], cfg['game_params'])
    gains, flow = sequence_payoffs(game, P, Q, matrix)
    wrappers = [ActorPolicy(game, actor) for actor in P]
    manifest = dict(format_version=1, seed=cfg['seed'], game=cfg['game'], version=version,
                    actor_ids=[p.policy_id for p in P], actor_hashes=[snapshot['registry'][p.policy_id]['sha256'] for p in P],
                    training_target_ids=[p.policy_id for p in targets], checkpoint_sha256=file_hash(run/'checkpoints'/f'{version:04d}.json'),
                    matrices_sha256=file_hash(run/snapshot['matrices']), config_sha256=file_hash(cfg_path),
                    context_sha256=file_hash(run/'context.pt'))
    for extra in budgets:
        result = fit_candidates(game, P, gains, flow, matrix, rewards, reference, epsilon, extra, targets, wrappers)
        path = output/f"seed{cfg['seed']}_extra{extra:g}.json"
        json_file(path, {**manifest, **result})
        print(f"{path}: {len(result['weights'])} mixtures, max risk increase "
              f"{result['baseline_worst'] - min(result['worst_returns']):.10f}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--extra', nargs='+', type=float, default=[0., .005])
    p.add_argument('--epsilon', type=float, default=.025)
    args = p.parse_args()
    train(args.run, args.output, args.extra, args.epsilon)
