"""Nested, equal-budget risk expansion on frozen DACE populations."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from dace import checkpoints as store, risk
from dace.experiment import config, file_hash, json_file, lock, locked_config, stream, write_text
from dace.lp import relative_floor, solve_frontier
from dace.ppo import train_relative_rival
from experiments.coverage import frozen_inputs, train_arm

MODES = ('original', 'coverage')
BASE_MODES = ('original', 'repeat', 'screen', 'coverage')


def preset(args):
    src = Path(args.prefix)
    settings = config(src / 'config_resolved.yaml')
    seeds = args.seeds or settings['seeds']
    if not seeds or not set(seeds).issubset(settings['seeds']) or len(set(seeds)) != len(seeds):
        raise ValueError('Select distinct seeds from the baseline experiment')
    n = settings['limit']
    milestones = args.cycles
    if n < 1 or settings['attacks'] > n or sorted(set(milestones)) != milestones or milestones[0] != 1:
        raise ValueError('Expected increasing cycle numbers starting at 1')
    settings.update(prefix=str(src), output=args.output, seeds=seeds, cycles=milestones,
                    budgets=[0]+[2*n*i for i in milestones], protocol='nested-v1',
                    fresh=min(n, 4), modes=list(MODES))
    return SimpleNamespace(**settings)


def export(path, rows):
    write_text(path, pd.DataFrame(rows).to_csv(index=False, lineterminator='\n'))


def validate_assets(folder, r, field, name, steps):
    if r['stats']['actual_steps'] != steps or list(r[field]) != [name]:
        raise ValueError(f'Wrong policy or budget for {name}')
    asset = r[field][name]
    if file_hash(folder / asset['path']) != asset['sha256']:
        raise ValueError(f'Changed weights: {name}')


def cycle_order(order, seed, cycle):
    if cycle == 0:
        return order
    idx = np.random.default_rng(stream(seed, 'scale-order', cycle)).permutation(len(order))
    return [order[i] for i in idx]


class Trial:
    def __init__(self, args, seed):
        self.args, self.seed = args, seed
        self.root = Path(args.output) / str(seed)
        self.previous = Path(args.prefix) / str(seed)
        (self.game, self.sampler, self.cfg, self.P, self.T, self.p,
         self.initial, self.R, self.order) = frozen_inputs(args, seed)
        self.sigma, = self.cfg['risk_grid']
        self.size = 2 * len(self.order)
        self.fixed = len(BASE_MODES)*args.attacks
        self.total = self.fixed + (len(args.cycles)-1)*len(MODES)*args.fresh
        if self.size != 2*args.limit or self.sigma != .025:
            raise ValueError('Unexpected number of targets or threshold')
        # Pin the exact starting matrices, asset manifests, call records and held-out opponents.
        src = Path(args.source)/'leduc'/'dace'/str(seed)
        snap = store.latest(src)
        files = [src/snap['matrices'], src/'config_resolved.yaml', self.previous/'summary.csv']
        for mode in MODES:
            for i in range(self.size):
                path = self.previous/mode/f'call_{i:03}.json'
                record = store.read(path)
                validate_assets(path.parent, record, 'policy', f's{seed}.{mode}.{i}', args.steps)
                if record['evidence']['count'] != args.checks:
                    raise ValueError('Confirmation budget changed')
                files.append(path)
        audits = sorted(self.previous.glob('audit-*.json'))
        files.extend(audits)
        if len(audits) != self.fixed:
            raise ValueError('Incomplete historical audit')
        manifest = dict(files={str(f): file_hash(f) for f in files}, source=store.fingerprint(snap),
                        order=[list(t) for t in self.order])
        path = self.root/'source.json'
        if path.exists() and store.read(path) != manifest:
            raise ValueError('The source run changed. Use a separate output directory.')
        json_file(path, manifest)
        self.stats = {}
        self.snapshots = {}
        self.summary = pd.read_csv(self.previous/'summary.csv').set_index('mode')

    def extend(self, mode, cycle, M):
        folder = (self.previous if cycle == 0 else self.root)/mode
        order = cycle_order(self.order, self.seed, cycle)
        matrix, records = train_arm(folder, mode, self.args, self.game, self.sampler, self.cfg,
                                    self.seed, self.P, self.p, M, self.R, order, offset=cycle*self.size)
        if not cycle and matrix.shape[1] != self.summary.loc[mode,'columns']:
            raise ValueError('Mismatched reconstructed baseline')
        for rec in records:
            validate_assets(folder, rec, 'policy', rec['name'], self.args.steps)
        return matrix, records

    def cache_attack(self, folder, name, key):
        record = store.read(folder/f'{name}.json')
        validate_assets(folder, record, 'registry', name, self.args.steps)
        path = self.root/'independent'/f'{name}.json'
        meta = dict(key=key, sha256=record['registry'][name]['sha256'], count=self.args.checks)
        if path.exists():
            data = store.read(path)
            if data['meta'] != meta:
                raise ValueError(f'Changed audit inputs for {name}')
            values = np.asarray(data['stats'])
        else:
            print('sampling', self.seed, name, flush=True)
            rival, = store.load_actors(folder, record, [name])
            values = risk.sample_losses(self.sampler, self.P, rival, self.p, key, self.args.checks)
            json_file(path, dict(meta=meta, stats=values.tolist()))
        # Match the cached row layout on first use as well as on restart.
        self.stats[name] = np.ascontiguousarray(values)

    def prepare(self):
        self.stats.clear()
        for mode in MODES:
            self.extend(mode, 0, self.initial)
        for mode in BASE_MODES:
            for k, _ in self.order[:self.args.attacks]:
                key = stream(stream(self.seed, 'independent'), 'audit', len(self.stats))
                self.cache_attack(self.previous, f'audit-{mode}-{k}', key)
        print('verified prefix', self.seed, self.size, 'per arm, attacks', self.fixed, flush=True)

    def expand(self, mode, cycle):
        matrix, records = self.chains[mode]
        new, calls = self.extend(mode, cycle, matrix)
        self.chains[mode] = (new, records+calls)
        print('cycle complete', self.seed, mode, cycle+1, 'columns', new.shape[1], flush=True)

    def freeze(self, mode, cycle):
        """Evaluate target gains on fresh draws, independent of the training table."""
        M, records = self.chains[mode]
        budget = self.size*cycle
        if len(records) != budget:
            raise ValueError('Unexpected response count')
        path = self.root/mode/f'stage_{budget:03}.json'
        digest = store.fingerprint(M.tolist())
        if path.exists():
            report = store.read(path)
            if report['matrix'] != digest:
                raise ValueError(f'Stage inputs changed: {path}')
        else:
            floor = relative_floor(M, self.p, self.sigma)
            targets = []
            for k, _ in self.order:
                x = solve_frontier(M, self.R[:, k], floor).x
                check = risk.confirm(self.sampler, self.P, self.T[k], self.p, dict(task=x),
                                     stream(self.seed, 'target-check', k), self.args.checks, self.sigma, .05)
                targets.append(dict(k=k, mix=x.tolist(), gain=-check['task']['mean']))
            gain = float(np.mean([t['gain'] for t in targets]))
            if cycle == 1 and not np.isclose(gain, self.summary.loc[mode,'gain'], atol=1e-8, rtol=0):
                raise ValueError('First-cycle return did not reproduce the original experiment')
            report = dict(matrix=digest, targets=targets, gain=gain)
            json_file(path, report)
        self.snapshots[mode, budget] = M, report

    def challenge(self, cycle, stage):
        """Attack both frozen arms on the same rotating subset of targets."""
        budget = self.size*cycle
        for mode in MODES:
            _, report = self.snapshots[mode, budget]
            for i in range(self.args.fresh):
                pos = (self.args.attacks + stage*self.args.fresh + i) % len(self.order)
                t = report['targets'][pos]
                name = f'new-{budget}-{mode}-{t["k"]}'
                folder = self.root/'attacks'
                path = folder/f'{name}.json'
                key = stream(self.seed, 'scale-test', budget, mode, t['k'])
                if not path.exists():
                    print('held-out training', self.seed, name, flush=True)
                    rival, stats = train_relative_rival(self.game, self.P, self.p, t['mix'],
                                                        self.args.steps, key, self.cfg, name)
                    registry = {}
                    store.register(folder, registry, [rival])
                    json_file(path, dict(seed=key, stats=stats, mixture=t['mix'], registry=registry))
                elif store.read(path)['mixture'] != t['mix']:
                    raise ValueError(f'Stale attack {name}')
                self.cache_attack(folder, name, stream(key, 'assessment'))

    def assess(self):
        # Only the underlying per-actor estimates require joint error control.
        # The resulting intervals hold for every x and hence every stage and arm.
        error = .05 / (len(self.args.seeds)*self.total)
        for (mode, budget), (M, _) in self.snapshots.items():
            floor = relative_floor(M, self.p, self.sigma)
            for name, stats in self.stats.items():
                key = mode, budget, name
                if key not in self.bounds:
                    self.bounds[key] = risk.audit_column(name, stats, M, floor, self.sigma,
                                                        self.args.checks, error)
        rows = []
        for mode in MODES:
            latest = self.chains[mode][1]
            for budget in sorted(b for m,b in self.snapshots if m == mode):
                M, report = self.snapshots[mode,budget]
                scores = [self.bounds[mode,budget,name] for name in self.stats]
                fixed = max(item['estimate'] for item in scores[:self.fixed])
                if budget == self.size and not np.isclose(fixed, self.summary.loc[mode,'estimate'],
                                                         atol=1e-8, rtol=0):
                    raise ValueError('Could not reproduce first-cycle independent risk')
                lo, value, hi = [max(item[col] for item in scores) for col in ('lower','estimate','upper')]
                status = 'violation' if lo > self.sigma else 'below' if hi <= self.sigma else 'unresolved'
                rows.append(dict(seed=self.seed, mode=mode, budget=budget, steps=budget*self.args.steps,
                                 admitted=M.shape[1]-self.initial.shape[1], columns=M.shape[1],
                                 gain=report['gain'], fixed=fixed, attacks=len(scores), estimate=value,
                                 lower=lo, upper=hi, status=status,
                                 seconds=sum(r['seconds'] for r in latest[:budget])))
        export(self.root/'audit.csv', [dict(seed=self.seed, mode=m, budget=b, **record)
                                      for (m,b,_),record in self.bounds.items()])
        export(self.root/'summary.csv', rows)
        return rows

    def init_chain(self):
        self.bounds = {}
        self.chains = {mode: (self.initial, []) for mode in MODES}
        self.cuts = {mode: [] for mode in MODES}

    def measure_cuts(self, mode):
        """Re-solve all target LPs immediately before each admitted constraint."""
        _, records = self.chains[mode]
        rows = self.cuts[mode]
        M = self.initial
        for i, rec in enumerate(records):
            if i >= len(rows):
                removed, excess = 0, 0.
                if rec['decision']:
                    floor = relative_floor(M, self.p, self.sigma)
                    mixes = np.stack([solve_frontier(M, self.R[:, k], floor).x for k,_ in self.order])
                    gaps = (self.p-mixes) @ rec['column'] - self.sigma
                    removed = int(np.count_nonzero(gaps > 1e-7))
                    excess = float(np.maximum(gaps, 0).mean())
                rows.append(dict(seed=self.seed, mode=mode, call=i+1, kind=rec['kind'],
                                 admitted=bool(rec['decision']), excluded=removed, mean_excess=excess))
            if rec['decision']:
                M = np.column_stack((M, rec['column']))
        export(self.root/mode/'cuts.csv', rows)


def run(args, trials):
    root = Path(args.output)
    summary = root/'summary.csv'
    published = pd.read_csv(summary).budget.max() if summary.exists() else -1
    for trial in trials:
        trial.init_chain()
    start = 0
    for stage, end in enumerate([0]+args.cycles):
        for cycle in range(start, end):
            for trial in trials:
                for mode in MODES:
                    trial.expand(mode, cycle)
        start = end
        all_rows = []
        for trial in trials:
            for mode in MODES:
                trial.freeze(mode, end)
            if stage >= 2:
                trial.challenge(end, stage-2)
            if end*trial.size < published:
                continue
            for mode in MODES:
                trial.measure_cuts(mode)
            all_rows.extend(trial.assess())
        # Publish only complete comparisons. Earlier stages use the same enlarged bank.
        if not all_rows:
            continue
        cuts = [row for trial in trials for mode in MODES for row in trial.cuts[mode]]
        if cuts:
            export(root/'cuts.csv', cuts)
        if stage:
            plot(root, pd.DataFrame(all_rows), pd.DataFrame(cuts), trials[0].sigma)
        export(summary, all_rows)
        print('stage', end*trials[0].size, 'complete', flush=True)


def plot(root, stages, cuts, sigma):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    with plt.rc_context({'font.family':'Microsoft YaHei', 'font.size':10, 'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False}):
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.1), layout='constrained')
        budgets = sorted(stages.budget.unique())
        for mode, color, label, mark in [('original','#22669D','原始顺序','o'),
                                          ('coverage','#CD5825','动态覆盖','s')]:
            group = stages[stages['mode']==mode]
            per_call = cuts[cuts['mode']==mode].copy()
            per_call['budget'] = pd.cut(per_call.call, budgets, labels=budgets[1:])
            for ax, field in zip(axes, ['estimate','gain','excluded','mean_excess']):
                data = group if field in group else per_call
                points = data.groupby(['seed','budget'], observed=True)[field].mean().unstack(0)
                xx = np.asarray(points.index, dtype=float)
                ax.plot(xx, points.mean(axis=1), color=color, marker=mark, lw=1.8, ms=5, label=label)
                if points.shape[1] > 1:
                    ax.fill_between(xx, points.min(axis=1).to_numpy(), points.max(axis=1).to_numpy(),
                                    color=color, alpha=.12)
        axes[0].axhline(sigma, color='#454545', ls='--', lw=1.1, label=f'上限 {sigma:g}')
        axes[0].legend(frameon=False, fontsize=8)
        for i, (ax,title) in enumerate(zip(axes,['最大退化','目标收益增量','每次排除的目标解数','每次排除的平均超额'])):
            ax.grid(axis='y', color='#DFE5EB')
            ax.set_axisbelow(True)
            ax.set_title(title, fontsize=12)
            ax.set_xlabel('累计反制训练次数' if i < 2 else '区间终点（训练次数）')
            ax.set_xticks(budgets if i < 2 else budgets[1:])
            ax.tick_params(axis='x', labelsize=8)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            if i >= 2:
                ax.set_ylim(bottom=0)
        n = stages.seed.nunique()
        fig.suptitle(f'每个种子共用 {stages.attacks.max()} 个独立对手    ·    实线为 {n} 个种子的均值，阴影为种子范围', fontsize=11)
        for ext in ('pdf', 'png'):
            fig.savefig(root/f'scale_{budgets[-1]:03}.{ext}', dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='outputs_sampling_coverage')
    parser.add_argument('--output', default='outputs_risk_scale')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--cycles', type=int, nargs='+', default=[1,2,3,6,12])
    parser.add_argument('--prepare', action='store_true')
    params = parser.parse_args()
    args = preset(params)
    root = Path(args.output)
    with lock(root/'.lock'):
        locked_config(root, vars(args))
        trials = [Trial(args, seed) for seed in args.seeds]
        for trial in trials:
            trial.prepare()
        if not params.prepare:
            run(args, trials)


if __name__ == '__main__':
    main()
