"""Paired reward ablation on frozen historical DACE mixtures and pre-insertion matrices."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from dace import checkpoints as store
from dace.engine import Game
from dace.experiment import config, json_file, lock, locked_config, stream, write_text
from dace.poker import PokerSampler
from dace.ppo import train_relative_rival
from dace.risk import probe


def schedule(run, cfg):
    """One occurrence per target, balanced across the historical cycles."""
    warm = cfg['warmstart_br_rounds']
    first = store.read(run / 'checkpoints' / f'{warm:04}.json')
    targets = first['T']
    cycles, rest = divmod(cfg['expansion_blocks'], len(targets))
    if rest or not cycles:
        raise ValueError("Expected complete historical target cycles")
    chosen = []
    for block in range(cfg['expansion_blocks']):
        version = warm + 3 * block + 3
        snap = store.read(run / 'checkpoints' / f'{version:04}.json')
        event, = snap['oracle_events']
        if event['stage'] != 'risk_b' or event['matrix_version'] != version-1:
            raise ValueError("Expected paired relative-search checkpoints")
        if targets.index(event['target_id']) % cycles == block // len(targets):
            chosen.append((block, event))
    if sorted(e['target_id'] for _, e in chosen) != sorted(targets):
        raise ValueError("Target coverage mismatch")
    return chosen


def paired(args):
    out = Path(args.output)
    rows = []
    for seed in args.seeds:
        run = Path(args.source) / 'leduc' / 'dace' / str(seed)
        cfg = config(run / 'config_resolved.yaml')
        if cfg['exact_payoffs'] or cfg['seed'] != seed or cfg['game'] != 'leduc_poker':
            raise ValueError('Expected sampled Leduc source')
        game = Game(cfg['game'], cfg['game_params'])
        sampler = PokerSampler(game)
        for block, event in schedule(run, cfg)[:args.limit]:
            version = event['matrix_version']
            P, _, _, M, _, _ = store.load_population(run, version)
            anchor, mix = map(np.array, (event['anchor'], event['challenged']))
            sigma = event['epsilon']
            assert np.max((anchor-mix) @ M) <= sigma + 1e-7
            key = stream(seed, 'paired-reward', block)
            for reward in ('signed', 'conditional'):
                tag = f's{seed}-block{block+1:03}-{reward}'
                path = out / 'records' / f'{tag}.json'
                if not path.exists():
                    print('start', tag, flush=True)
                    start = time.monotonic()
                    rival, stats = train_relative_rival(game, P, anchor, mix, args.steps, key,
                                                        dict(cfg, relative_reward=reward), tag)
                    sample = probe(sampler, P, rival, anchor, mix, M, sigma, key,
                                   args.samples, args.checks, .05)
                    registry = {}
                    store.register(out, registry, [rival])
                    e = sample.evidence
                    row = dict(seed=seed, block=block+1, target=event['target_id'], version=version,
                               reward=reward, train_seed=key, steps=stats['actual_steps'],
                               seconds=time.monotonic()-start, task=e['task']['mean'],
                               boundary=e['boundary']['mean'], task_status=e['task']['status'],
                               boundary_status=e['boundary']['status'], sigma=sigma)
                    json_file(path, dict(row=row, stats=stats, policy=registry, evidence=e,
                                         column=sample.column.tolist(), witness=sample.witness.tolist()))
                row = store.read(path)['row']
                rows.append(row)
                print(row, flush=True)
                frame = pd.DataFrame(rows)
                write_text(out / 'results.csv', frame.to_csv(index=False, lineterminator='\n'))
                complete = frame.groupby(['seed','block']).reward.transform('size') == 2
                if complete.any():
                    data = frame[complete].copy()
                    for field in ['task', 'boundary']:
                        data[field + '_confirmed'] = data[field + '_status'] == 'violation'
                    summary = data.groupby(['seed','reward']).agg(
                        tasks=('task','size'), mean_task=('task','mean'), mean_boundary=('boundary','mean'),
                        task_hits=('task_confirmed','sum'), boundary_hits=('boundary_confirmed','sum'),
                        seconds=('seconds','sum'))
                    write_text(out / 'paired_summary.csv', summary.to_csv(lineterminator='\n'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='outputs_online_lp_warm100_expand102')
    p.add_argument('--output', default='outputs_sampling_relative')
    p.add_argument('--seeds', type=int, nargs='+', default=[11,22])
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--samples', type=int, default=16384)
    p.add_argument('--checks', type=int, default=65536)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    if min(args.steps, args.samples, args.checks) < 2 or (args.limit is not None and args.limit < 1):
        p.error("Invalid sampling or training budget")
    out = Path(args.output)
    with lock(out / '.lock'):
        locked_config(out, vars(args))
        paired(args)


if __name__ == '__main__':
    main()
