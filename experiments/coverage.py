"""Compare risk-bank expansion schedules with identical frozen actors and equal probe counts."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from dace import checkpoints as store, risk
from dace.engine import Game
from dace.experiment import config, json_file, lock, locked_config, stream, write_text
from dace.lp import padded_anchor, relative_floor, solve_frontier
from dace.poker import PokerSampler
from dace.ppo import train_relative_rival


def train_arm(folder, mode, args, game, sampler, cfg, seed, P, p, M, R, order, *, offset=0):
    """Separate challenge schedule from the decision to accept a boundary witness."""
    sigma, = cfg['risk_grid']
    state = risk.cycle_budget(0, len(order), len(order))
    block = 0
    records = []
    for call in range(offset, offset + 2*len(order)):
        path = folder / f'call_{call:03}.json'
        if not path.exists():
            k, actor = order[block]
            objective = R[:, k]
            kind = 'repeat' if mode in ('repeat', 'screen') and call % 2 else 'initial'
            if state['next']:
                item = state['next']
                kind, k, objective = item['kind'], item['k'], item['objective']
            if mode == 'original' and call % 2 == 0:
                mix = np.zeros(len(P))
                mix[actor] = 1.
                kind = 'actor'
            else:
                mix = solve_frontier(M, objective, relative_floor(M, p, sigma)).x
            key = stream(seed, 'fixed-population', call)
            name = f's{seed}.{mode}.{call}'
            print('start', name, kind, flush=True)
            started = time.monotonic()
            b, stats = train_relative_rival(game, P, p, mix, args.steps, key, cfg, name)
            sample = risk.probe(sampler, P, b, p, mix, M, sigma, key, args.samples, args.checks, .05)
            decision = risk.decide(sample, p, mix, sigma)
            if mode == 'original':
                decision = 'unconditional'
            elif mode == 'repeat' and decision == 'boundary':
                decision = None
            if mode == 'coverage':
                state = risk.next_challenge(state, block, k, R, sample, decision, key)
                advance = state['next'] is None
            else:
                advance = call % 2 == 1
            registry = {}
            store.register(folder, registry, [b])
            json_file(path, dict(name=name, block=block, call=call, seed=key, k=k, kind=kind,
                                 decision=decision, stats=stats, seconds=time.monotonic()-started,
                                 challenged=mix.tolist(), witness=sample.witness.tolist(),
                                 column=sample.column.tolist(), evidence=sample.evidence,
                                 policy=registry, state=state, advance=advance))
        record = store.read(path)
        if (record['call'] != call or record['block'] != block
                or record['seed'] != stream(seed, 'fixed-population', call)
                or record['name'] != f's{seed}.{mode}.{call}'
                or record['stats']['actual_steps'] != args.steps):
            raise ValueError(f'Checkpoint mismatch: {path}')
        records.append(record)
        if record['decision']:
            M = np.column_stack((M, record['column']))
        state = record['state']
        block += int(record['advance'])
    assert block == len(order) and not state['next']
    return M, records


def frozen_inputs(args, seed):
    source = Path(args.source) / 'leduc' / 'dace' / str(seed)
    cfg = config(source / 'config_resolved.yaml')
    if cfg['exact_payoffs'] or cfg['seed'] != seed or cfg['game'] != 'leduc_poker':
        raise ValueError("Expected sampled Leduc checkpoints")
    cfg['relative_reward'] = 'conditional'
    game = Game(cfg['game'], cfg['game_params'])
    sampler = PokerSampler(game)
    end = cfg['warmstart_br_rounds'] + 3*cfg['expansion_blocks']
    snap = store.read(source / 'checkpoints' / f'{end:04}.json')
    P, _, T, M, R, _ = store.load_population(source, end)
    anchor = padded_anchor(snap['anchor'], len(P))
    sigma, = cfg['risk_grid']
    initial = M[:, :cfg['warmstart_br_rounds']+1]
    # Use the last historical target cycle only to identify each target's raw actor.
    order = []
    for i in range(len(T)):
        version = end - 3*(len(T)-1-i)-2
        step = store.read(source / 'checkpoints' / f'{version:04}.json')
        assert step['stage'] == 'adaptive_a'
        order.append((step['oracle_events'][0]['task_id'], step['n']-1))
    assert sorted(k for k, _ in order) == list(range(len(T)))
    order = order[:args.limit]
    return game, sampler, cfg, P, T, anchor, initial, R, order


def compare(args, out, seed):
    game, sampler, cfg, P, T, anchor, initial, R, order = frozen_inputs(args, seed)
    sigma, = cfg['risk_grid']
    arms = {}
    for mode in ('original', 'repeat', 'screen', 'coverage'):
        arms[mode] = train_arm(out/mode, mode, args, game, sampler, cfg, seed,
                               P, anchor, initial, R, order)

    # Freeze every arm before training a common, independent attack bank.
    attacks = []
    report = []
    for mode, (matrix, records) in arms.items():
        floor = relative_floor(matrix, anchor, sigma)
        gains = []
        for i, (k, _) in enumerate(order):
            mix = solve_frontier(matrix, R[:, k], floor).x
            check = risk.confirm(sampler, P, T[k], anchor, dict(task=mix), stream(seed,'target-check',k),
                                 args.checks, sigma, .05)
            gains.append(-check['task']['mean'])
            if i >= args.attacks:
                continue
            name = f'audit-{mode}-{k}'
            path = out / (name+'.json')
            if not path.exists():
                print('audit training', seed, name, flush=True)
                key = stream(seed, 'held-out-rival', mode, k)
                rival, stats = train_relative_rival(game, P, anchor, mix, args.steps, key, cfg, name)
                registry = {}
                store.register(out, registry, [rival])
                json_file(path, dict(registry=registry, stats=stats, seed=key, mixture=mix.tolist()))
            attacks.extend(store.load_actors(out, store.read(path), [name]))
        report.append(dict(seed=seed, mode=mode, steps=sum(e['stats']['actual_steps'] for e in records),
                           columns=matrix.shape[1], added=matrix.shape[1]-initial.shape[1],
                           gain=float(np.mean(gains)), seconds=sum(e['seconds'] for e in records)))
    for row in report:
        mode = row['mode']
        matrix, _ = arms[mode]
        rows = risk.audit_bank(sampler, P, attacks, matrix, anchor, sigma, stream(seed,'independent'),
                               args.checks, error=.05/len(arms))
        write_text(out / mode / 'audit.csv', pd.DataFrame(rows).to_csv(index=False, lineterminator='\n'))
        for col in ['lower','estimate','upper']:
            row[col] = max(r[col] for r in rows)
        row['status'] = ('violation' if row['lower'] > sigma else
                         'below' if row['upper'] <= sigma else 'unresolved')
        print(row, flush=True)
    write_text(out/'summary.csv', pd.DataFrame(report).to_csv(index=False, lineterminator='\n'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='outputs_online_lp_warm100_expand102')
    parser.add_argument('--output', default='outputs_sampling_coverage')
    parser.add_argument('--seeds', nargs='+', type=int, default=[11,22])
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--samples', type=int, default=16384)
    parser.add_argument('--checks', type=int, default=65536)
    parser.add_argument('--attacks', type=int, default=3)
    parser.add_argument('--limit', type=int, default=17)
    args = parser.parse_args()
    if not 1 <= args.attacks <= args.limit <= 17 or min(args.steps,args.samples,args.checks)<2:
        parser.error("Invalid sample budget or target count")
    root = Path(args.output)
    with lock(root / '.lock'):
        locked_config(root, vars(args))
        for seed in args.seeds:
            out = root / str(seed)
            if not (out/'summary.csv').exists():
                compare(args, out, seed)


if __name__ == '__main__':
    main()
