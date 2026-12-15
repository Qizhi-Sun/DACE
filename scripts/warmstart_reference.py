"""Exact evaluation of the frozen first-stage Nash comparator for Leduc reports."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from dace.controlled import opponent_suite
from dace.engine import Game
from dace.experiment import config, require_final
from dace.lp import nash
from dace.offline_candidates import file_hash
from dace.population import load_population
from scripts.train_candidates import ActorPolicy, audited_worst


@lru_cache(maxsize=None)
def reference(run, seed, learned_checkpoints):
    run = Path(run)
    cfg = config(run/'config_resolved.yaml')
    version = cfg['warmstart_br_rounds']
    snap = json.loads((run/'checkpoints'/f'{version:04d}.json').read_text())
    if cfg['seed'] != seed or snap['stage'] != 'warm' or snap['block'] != version - 1:
        raise ValueError(f'Unexpected warm-start checkpoint at {run}')
    actors, _, _, matrix, _, value = load_population(run, version)
    weights = np.asarray(snap['x_ne'])
    np.testing.assert_allclose(min(weights @ matrix), nash(matrix)[2], atol=1e-8, rtol=0)
    game = Game(cfg['game'], cfg['game_params'])
    worst = audited_worst(game, [ActorPolicy(game, a) for a in actors], weights)

    def payoff(rival):
        return sum(w * game.exact_tree.evaluate(actor, rival)[0]
                   for w, actor in zip(weights, actors, strict=True) if w > 0)

    cases, policies, _ = opponent_suite(game)
    values = {p.policy_id: payoff(p) for p in policies}
    # Replay the deterministic fixed-switch schedule with the original match protocol.
    by_hand = {}
    for case in cases:
        if case.kind not in ('fixed', 'fixed_switch'):
            raise ValueError(f'Opponent requires a fresh rollout: {case.identity}')
        state = case.start(0)
        returns = []
        for _ in range(64):
            returns.append(values[state.policy.policy_id])
            state.update(None, 0)
        by_hand[case.identity] = returns
    for method, digest in learned_checkpoints:
        base = Path('outputs/leduc')/method/'11'
        final = require_final(base, config(base/'config_resolved.yaml'))
        if file_hash(base/'checkpoints'/f'{final["version"]:04d}.json') != digest:
            raise ValueError(f'Learned opponent changed: {method}')
        own, rivals, _, bank, _, _ = load_population(base, final['version'])
        if method == 'nash_standard':
            target = sum(p * payoff(b) for p, b in zip(nash(bank)[1], rivals, strict=True) if p > 0)
        elif method == 'selfplay':
            target = payoff(own[0])
        else:
            raise ValueError(f'Unknown learned opponent: {method}')
        by_hand[method] = [target] * 64
    return by_hand, value - worst
