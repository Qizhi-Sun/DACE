"""Resume the sampled relative-loss experiment and independently audit its frozen options."""
import argparse
import json

import numpy as np

from dace.banks import build_bank
from dace.context import load_context, train_context
from dace.experiment import config, initialize, json_file, lock
from dace.relative import Population, progress


def audit(game, actors, options, cfg, run):
    from scripts.train_candidates import ActorPolicy, audited_worst
    wrapped = [ActorPolicy(game, a) for a in actors]
    worst = np.array([audited_worst(game, wrapped, row) for row in options])
    drops = worst[0] - worst
    result = dict(worst=worst.tolist(), differences=drops.tolist(),
                  max_increase=float(drops.max()),
                  violations=int((drops > cfg['relative']['sigma'] + 1e-8).sum()))
    json_file(run / 'exact_audit.json', result)
    progress('exact_audit', **result)


def train(cfg, seed):
    cfg = dict(cfg, method='relative', seed=seed)
    hp = cfg['relative']
    if (cfg['exact_payoffs'] or hp['sigma'] < 0 or not 0 < hp['min_share'] <= 1
            or min(hp['search_restarts'], hp['dual_every'], hp['repair_steps']) <= 0
            or min(hp['selection_episodes'], hp['audit_episodes'], hp['dual_episodes']) < 2):
        raise ValueError('Invalid relative PPO configuration')
    game, run = initialize(cfg, 'relative', seed)
    with lock(run / '.relative.lock'):
        progress('targets', seed=seed, run=str(run))
        _, targets = build_bank(game, cfg, seed, 'target')
        pop = Population(game, cfg, seed, run, targets)
        pop.train()
        if (run / 'frozen.json').exists():
            data = json.loads((run / 'frozen.json').read_text())
            actors, options = pop.load(data['actors']), np.asarray(data['options'])
        else:
            actors, options = pop.freeze()
        progress('context', seed=seed)
        if (run / 'context.pt').exists():
            load_context(game, actors, cfg, run)
        else:
            training, _ = build_bank(game, cfg, seed, 'train')
            validation, _ = build_bank(game, cfg, seed, 'val')
            train_context(game, actors, pop.risks, np.asarray(json.loads(
                (run / 'frozen.json').read_text())['M']), training, validation, cfg, seed, run,
                behavior_mix=options.mean(axis=0))
        if not (run / 'exact_audit.json').exists():
            audit(game, actors, options, cfg, run)
        progress('done', seed=seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/leduc_relative.yaml')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    cfg = config(args.config)
    for seed in cfg['seeds'] if args.seed is None else [args.seed]:
        train(cfg, seed)
