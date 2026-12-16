"""Compare the deployed selector, a train-only static mixture, and a hindsight oracle."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dace.controlled import opponent_suite
from dace.engine import Game
from dace.evaluation import as_csv
from dace.experiment import config, file_hash, require_final
from dace.lp import nash
from dace.offline_candidates import load_candidate_agent
from dace.checkpoints import load_population


def compare_seed(output, run, seed):
    folder = output/'eval'/str(seed)/'0'
    settings = json.loads((folder/'settings.json').read_text())
    lib_path = output/'candidates'/f'seed{seed}_extra0.json'
    library = json.loads(lib_path.read_text())
    if settings['mode'] != 'candidate' or settings['library'] != file_hash(lib_path) or library['extra'] != 0.:
        raise ValueError(f'Candidate library does not match results for seed {seed}')
    summary = pd.read_csv(folder/'summary.csv').set_index('opponent')
    agent = load_candidate_agent(run, lib_path)
    game_cfg = config(run/'config_resolved.yaml')
    game = Game(game_cfg['game'], game_cfg['game_params'])
    cases, _, _ = opponent_suite(game)
    opponents = {c.identity: ([c.first], [1.]) for c in cases if c.identity.startswith('fixed_')}
    for method, expected_digest in settings['learned'].items():
        base = run.parent.parent/method/'11'
        snap = require_final(base, config(base/'config_resolved.yaml'))
        if expected_digest != file_hash(base/'checkpoints'/f'{snap["version"]:04d}.json'):
            raise ValueError('Learned opponent changed since evaluation')
        own, rivals, _, matrix, _, _ = load_population(base, snap['version'])
        opponents[method] = (rivals, nash(matrix)[1]) if method == 'nash_standard' else ([own[0]], [1.])

    rows = []
    static_idx = library['target_ids'].index('mean_training_target')
    for name, (rivals, probs) in opponents.items():
        u = sum(p*np.array([game.exact_tree.evaluate(actor, rival)[0] for actor in agent.actors])
                for p, rival in zip(probs, rivals, strict=True) if p > 0)
        values = agent.weights @ u
        observed = summary.loc[name]
        if not np.isclose(values[0], observed.pool_nash, rtol=0, atol=1e-9):
            raise ArithmeticError('Baseline payoff differs from the matched rollout')
        best_idx = int(np.argmax(values))
        static = values[static_idx]
        adaptive = observed.expected_return
        if adaptive > values[best_idx]+1e-9:
            raise ArithmeticError('Adapter exceeds candidate oracle')
        rows.append(dict(seed=seed, opponent=name, pool_nash=values[0],
                         static_mean_training=static, adaptive=adaptive, candidate_oracle=values[best_idx],
                         oracle_candidate=library['target_ids'][best_idx],
                         static_gain_vs_pool=static-values[0], adaptive_gain_vs_pool=adaptive-values[0],
                         adaptive_minus_static=adaptive-static, oracle_minus_adaptive=values[best_idx]-adaptive))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/normal_deploy'))
    p.add_argument('--root', type=Path, default=Path('outputs/leduc/dace'))
    p.add_argument('--seeds', type=int, nargs='+', default=[11,22,33])
    args = p.parse_args()
    rows = [row for seed in args.seeds for row in compare_seed(args.output, args.root/str(seed), seed)]
    frame = pd.DataFrame(rows)
    as_csv(frame, args.output/'choice.csv')
    print(frame.groupby('opponent')[['static_gain_vs_pool','adaptive_gain_vs_pool',
                                     'adaptive_minus_static','oracle_minus_adaptive']].mean())
