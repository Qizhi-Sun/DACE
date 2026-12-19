"""Publish Markdown and reproducible figures from a completed experiment grid."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import t

from dace.evaluation import as_csv, intervals
from dace.deployment import combinations, needs_context
from dace.experiment import config, lock, require_final, write_text
from scripts.report_style import REPORT_STYLE


GAMES = {'leduc_poker': 'Leduc Poker', 'kuhn_poker': 'Kuhn Poker',
         'markov_soccer': 'Markov Soccer', 'oshi_zumo': 'Oshi Zumo'}
MODES = {'lp': 'GRU+LP', 'nash': 'Fixed Nash', 'argmax': 'GRU argmax',
         'no_history': 'No history+LP', 'random_context': 'Random context+LP',
         'exp3': 'EXP3', 'interpolation': 'Nash-BR interpolation',
         'selfplay': 'Self-play', 'uniform': 'Uniform'}
NAMES = {'dace': 'DACE', 'nash': 'Nash-PSRO', 'uniform': 'Uniform-PSRO',
         'psd': 'PSD-PSRO', 'random_task': 'Random task', 'target_only': 'Target only',
         'selfplay': 'PPO self-play', 'nash_standard': 'Standard Nash-PSRO'}
PRIMARY = {'nash': 'nash', 'uniform': 'uniform', 'selfplay': 'selfplay', 'nash_standard': 'nash'}
ARTIFACTS = ('config_resolved.yaml', 'static.csv', 'frontier.csv', 'summary.csv', 'adaptation_curve.csv',
             'audit.csv', 'match_returns.parquet', 'test_split.json',
             'oracle_log.jsonl', 'environment.json')


def expected_runs(cfg, seeds, methods):
    for seed in seeds or cfg['seeds']:
        for method in methods or cfg['methods']:
            resolved = dict(cfg, method=method, seed=seed)
            path = Path(cfg['output_root']) / cfg['label'] / method / str(seed)
            yield path, resolved


def missing_results(grid):
    """The evaluation only publishes audit.csv after all configured audits finish."""
    for path, cfg in grid:
        try:
            require_final(path, cfg)
        except ValueError:
            yield path, '种群检查点'
            continue
        names = ARTIFACTS
        if cfg.get('risk_search'):
            names += ('coverage.csv',)
        elif cfg['game'] in ('kuhn_poker', 'leduc_poker'):
            names += ('online_risk.csv',)
        if needs_context(cfg['method']):
            names += ('context.pt', 'context_metrics.json')
        missing = [name for name in names if not (path / name).is_file()]
        if missing:
            yield path, ', '.join(missing)


def load_runs(grid):
    tables = {name: [] for name in ('static', 'frontier', 'summary', 'adaptation_curve', 'audit')}
    records = []
    for path, cfg in grid:
        method, seed = cfg['method'], cfg['seed']
        if config(path / 'config_resolved.yaml') != cfg:
            raise ValueError(f'{path} was run with a different configuration')
        state = require_final(path, cfg)
        expected = set(combinations(cfg))
        bank = pd.DataFrame(json.loads((path / 'test_split.json').read_text()))
        families = bank.set_index('identity')['family']
        if cfg.get('risk_search'):
            tables.setdefault('coverage', [])
        elif cfg['game'] in ('kuhn_poker', 'leduc_poker'):
            tables.setdefault('online_risk', [])
        for name, parts in tables.items():
            frame = pd.read_csv(path / f'{name}.csv').assign(method=method, seed=seed)
            if name in ('summary', 'adaptation_curve', 'audit', 'online_risk'):
                actual = set(frame[['mode', 'epsilon', 'horizon']].itertuples(index=False, name=None))
                if actual != expected:
                    raise ValueError(f'{path}/{name}.csv has an incomplete experiment grid')
            if name in ('summary', 'adaptation_curve'):
                keys = ['mode', 'epsilon', 'horizon', 'opponent']
                if name == 'adaptation_curve':
                    keys.append('episode')
                if frame.duplicated(keys).any() or set(frame.opponent) != set(families.index):
                    raise ValueError(f'{path}/{name}.csv has inconsistent test opponent records')
                count = len(families) * sum(h if name == 'adaptation_curve' else 1 for _, _, h in expected)
                if len(frame) != count:
                    raise ValueError(f'{path}/{name}.csv has missing test opponent records')
                frame['family'] = frame.opponent.map(families)
            if name == 'online_risk':
                if (len(frame) != len(expected)
                        or not frame.hands.eq(frame.horizon * cfg['test_matches'] * len(families)).all()):
                    raise ValueError(f'{path}/online_risk.csv has an incomplete audit')
            if name == 'audit':
                sizes = frame.groupby(['mode', 'epsilon', 'horizon'])
                if (not sizes.size().eq(cfg['audit_seeds']).all()
                        or not sizes.selected.sum().eq(1).all()
                        or not np.isfinite(frame.loc[frame.selected, 'heldout_return']).all()):
                    raise ValueError(f'{path}/audit.csv has an incomplete audit')
            if name in ('static', 'frontier'):
                if state['version'] not in frame.version.values:
                    raise ValueError(f'{path}/{name}.csv has no evaluation of the final population')
            parts.append(frame)
        games = pq.read_metadata(path / 'match_returns.parquet').num_rows
        if games != len(families) * cfg['test_matches'] * sum(h for _, _, h in expected):
            raise ValueError(f'{path}/match_returns.parquet has an unexpected number of episodes')
        context_path = path / 'context_metrics.json'
        context = json.loads(context_path.read_text()) if needs_context(method) else {}
        events = [json.loads(row) for row in (path / 'oracle_log.jsonl').read_text().splitlines()]
        records.append(dict(path=path, method=method, seed=seed, episodes=games,
                            A=state['n'], B=state['m'], v_ref=state['v_ref'], steps=state['total_br_steps'],
                            context=context.get('training_prefixes', 0),
                            environment=json.loads((path / 'environment.json').read_text()),
                            gpu_hours=sum(e.get('stats', {}).get('gpu_hours', 0) for e in events),
                            events=events, opponents=len(families), families=tuple(sorted(families.unique()))))
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}, records


def final_rows(frame):
    return frame[frame.version.eq(frame.groupby(['method', 'seed']).version.transform('max'))]


def score(values):
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return '—'
    mean = values.mean()
    if len(values) == 1:
        return f'{mean:.4f}（1）'
    margin = t.ppf(.975, len(values) - 1) * values.sem()
    return f'{mean:.4f} [{mean-margin:.4f}, {mean+margin:.4f}]（{len(values)}）'


def by_seed(frame, metric):
    return frame.groupby('seed')[metric].mean()


def table(columns, rows):
    return (['| ' + ' | '.join(columns) + ' |',
             '| ' + ' | '.join(['---'] * len(columns)) + ' |']
            + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows] + [''])


def curves(ax, frame, axis, metric, keys):
    for key, data in frame.groupby(keys, sort=False):
        data = data.groupby([axis, 'seed'], as_index=False)[metric].mean()
        stats = data.groupby(axis)[metric].agg(['mean', 'sem', 'count']).reset_index()
        if stats['mean'].isna().all():
            continue
        spread = stats['sem'] * t.ppf(.975, stats['count'] - 1)
        label = (NAMES.get(key[0], key[0]) + ' / ' + MODES.get(key[1], key[1])
                 if isinstance(key, tuple) else NAMES.get(key, key))
        line, = ax.plot(stats[axis], stats['mean'], 'o-' if len(stats) < 12 else '-', ms=3, label=label)
        if spread.notna().any():
            ax.fill_between(stats[axis], stats['mean'] - spread, stats['mean'] + spread,
                            color=line.get_color(), alpha=.16)
    if ax.lines:
        ax.legend(fontsize=8, ncols=2)


def save_figure(fig, folder, stem):
    for extension in ('png', 'pdf'):
        path = folder / f'{stem}.{extension}'
        temp = path.with_name(f'.{path.name}')
        fig.savefig(temp, dpi=165, format=extension)
        temp.replace(path)
    plt.close(fig)


def at_point(frame, h, eps):
    """Fixed deployments have one point; risk-conditioned deployments use the declared budget."""
    budgeted = frame['mode'].isin({'lp', 'no_history', 'random_context', 'interpolation'})
    return frame[frame.horizon.eq(h) & frame.epsilon.eq(np.where(budgeted, eps, 0))]


def paired_line(left, right, metric):
    paired = pd.concat([by_seed(left, metric), by_seed(right, metric)], axis=1).dropna()
    if paired.empty:
        return None
    difference = paired.iloc[:, 0] - paired.iloc[:, 1]
    return (f'{score(difference)}，其中 {int((difference > 0).sum())}/{len(difference)} 个种子为正。')


def gain_summary(records):
    frame = pd.DataFrame([dict(method=r['method'], seed=r['seed'], stage=e['stage'], gain=e['C'])
                          for r in records for e in r['events']
                          if e.get('C') is not None and e['stage'] in ('equilibrium_a', 'adaptive_a')])
    rows = []
    if len(frame):
        for (method, stage), data in frame.groupby(['method', 'stage'], sort=False):
            rows.append((NAMES[method], '均衡响应' if stage == 'equilibrium_a' else '目标响应',
                         f'{(data.gain > 1e-9).sum()}/{len(data)}', score(by_seed(data, 'gain'))))
    return rows



@plt.rc_context(REPORT_STYLE)
def figures(tables, folder, h, eps):
    folder.mkdir(parents=True, exist_ok=True)
    frontier = final_rows(tables['frontier'])
    static = final_rows(tables['static'])
    metrics = ('unilateral_exploitability', 'nash_conv') if 'nash_conv' in static else (
        'reference_relative_shortfall_estimate', 'sampled_nash_conv_lower_estimate')
    labels = ('Static A shortfall', 'NashConv')
    if 'coverage' in tables:
        metrics = ('population_size', 'risk_size')
        labels = ('Actors', 'Admitted risk policies')
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    for ax, frame, axis, metric, y in zip(
        axes.flat, (frontier, frontier, tables['static'], tables['static']),
        ('epsilon', 'epsilon', 'version', 'version'),
        ('oracle_return', 'feasible', *metrics),
        ('Feasible oracle return', 'Feasible fraction', *labels)):
        curves(ax, frame, axis, metric, 'method')
        ax.set(xlabel='Risk budget ε' if axis == 'epsilon' else 'Checkpoint', ylabel=y)
    save_figure(fig, folder, 'frontier')

    summary = tables['summary']
    main = ((summary['mode'].isin(['lp', 'nash', 'selfplay', 'uniform']))
            | (summary.method.eq('dace') & summary['mode'].eq('no_history')))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    online = summary[summary.horizon.eq(h) & main]
    for (method, mode), part in online.groupby(['method', 'mode'], sort=False):
        points = part.groupby(['seed', 'epsilon'])[['independent_worst', 'mean_return']].mean()
        points = points.groupby('epsilon').mean()
        axes[0].plot(points.independent_worst, points.mean_return, 'o-', ms=4,
                     label=f'{NAMES[method]} / {MODES[mode]}')
    axes[0].set(xlabel='Independent worst expected payoff (higher is better)',
                ylabel='Observed mean return')
    axes[0].legend(fontsize=7, ncols=2)
    traces = at_point(tables['adaptation_curve'], h, eps)
    traces = traces[((traces.method.eq('dace')) & traces['mode'].isin(['lp', 'nash', 'no_history']))
                    | ((traces.method.eq('nash')) & traces['mode'].eq('lp'))]
    if traces.empty:
        traces = at_point(tables['adaptation_curve'], h, eps)
    curves(axes[1], traces, 'episode', 'reward', ['method', 'mode'])
    axes[1].set(xlabel=f'Episode in match (ε={eps:g} for LP)', ylabel='Observed mean return')
    save_figure(fig, folder, 'online')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for method, block in frontier[frontier.feasible].groupby('method', sort=False):
        means = block.groupby(['epsilon', 'seed'])[['oracle_return', 'independent_worst']].mean()
        means = means.groupby('epsilon').mean()
        axes[0].plot(means.independent_worst, means.oracle_return, 'o-', ms=4, label=NAMES[method])
    axes[0].set(xlabel='Independent worst expected payoff (higher is better)', ylabel='Feasible oracle return')
    if axes[0].lines:
        axes[0].legend(fontsize=8, ncols=2)
    selected = at_point(tables['audit'].loc[lambda data: data.selected], h, eps)
    selected = selected[selected.apply(lambda r: r['mode'] == PRIMARY.get(r['method'], 'lp'), axis=1)]
    for index, (method, block) in enumerate(selected.groupby('method', sort=False)):
        values = by_seed(block, 'heldout_return')
        for offset, val in zip(np.linspace(-.12, .12, len(values)), values):
            axes[1].scatter(val, index + offset, s=14, color='C0', alpha=.55)
        axes[1].scatter(values.mean(), index, s=36, marker='D', color='C1')
    axes[1].set(yticks=np.arange(selected.method.nunique()),
                yticklabels=[NAMES[m] for m in selected.method.unique()],
                xlabel='Held-out return against selected response')
    axes[1].axvline(0, color='0.6', lw=.8)
    axes[1].grid(False, axis='y')
    save_figure(fig, folder, 'risk')

    columns = ['method', 'mode', 'epsilon', 'horizon']
    metrics = ['mean_return', 'cumulative_return', 'independent_worst', 'regret',
               'first_4', 'first_8', 'first_16', 'post_switch_1', 'post_switch_4', 'post_switch_8']
    results = [intervals(summary, columns, metric).assign(metric=metric) for metric in metrics]
    as_csv(pd.concat(results, ignore_index=True), folder / 'online_metrics.csv')
    as_csv(intervals(tables['audit'].loc[lambda data: data.selected], columns, 'heldout_return'),
           folder / 'audit_metrics.csv')


def relative(path, base):
    return Path(path).relative_to(base).as_posix()


def markdown_game(cfg, tables, records, folder, base):
    env = records[0]['environment']
    game = GAMES.get(env['game'], env['game'])
    horizons = cfg['match_horizon']
    h = max(horizons)
    eps = min((x for x in cfg['risk_grid'] if x > 0), default=0.)
    static = final_rows(tables['static'])
    summary = tables['summary']
    audit = tables['audit']
    representative = at_point(summary, h, eps)
    dace = representative[representative.method.eq('dace') & representative['mode'].eq('lp')]
    headlines = []
    nash_label = '热启动固定 Nash'
    for reference, method, mode in [(nash_label, 'dace', 'nash'),
                                    ('同种群无历史 LP', 'dace', 'no_history'),
                                    ('Nash-PSRO＋相同在线 LP', 'nash', 'lp'),
                                    ('随机任务＋对偶 Oracle', 'random_task', 'lp'),
                                    ('任务调度＋仅目标响应', 'target_only', 'lp')]:
        other = representative[representative.method.eq(method) & representative['mode'].eq(mode)]
        delta = paired_line(dace, other, 'mean_return')
        if delta:
            headlines.append(f'- **DACE GRU＋LP 相对 {reference}** 的配对单局收益差为 {delta}')
    seeds = ', '.join(map(str, sorted({r['seed'] for r in records})))
    board = [f'## {game}', '',
             f'{len(records)} 组方法与种子组合，训练种子 {seeds}。每个配置对每个测试对手运行 '
             f'{cfg["test_matches"]} 场，每场 {"/".join(map(str,horizons))} 局。'
             f'每个种子 {min(r["opponents"] for r in records)} 个测试对手。'
             f'回报按 {env["normalization_scale"]:g} 归一化。', '',
             f'对照表固定在最长场次 H={h} 和首个正风险预算 ε={eps:g}。'
             '固定部署、EXP3 和无约束 argmax 使用各自唯一的配置。', ''] + headlines + ['']

    board += ['### 抗利用性审计', '',
              ('采样检查覆盖冻结 LP 可行域，结论只适用于留出对手库。' if 'coverage' in tables
               else '静态风险和 NashConv 由扑克博弈树上的精确响应求得。' if 'nash_conv' in static
               else '静态风险为相对参考值的 PPO 响应缺口估计。NashConv 基于找到的双方响应，受响应质量和采样误差影响。')
              + '在线审计栏为所选独立响应在留出场次上的己方收益，越高越好。'
              '每个点代表训练种子，菱形代表均值。', '',
              f'![潜在前沿的独立风险与在线学习型响应审计]({relative(folder / "risk.png", base)})', '',
              '左图展示可行潜在前沿在独立风险库上的表现。右图展示主要部署对阵学习型响应的表现。', '',
              f'[矢量版独立风险图]({relative(folder / "risk.pdf", base)})', '']
    static_key = ('unilateral_exploitability' if 'unilateral_exploitability' in static
                  else 'reference_relative_shortfall_estimate')
    conv = 'nash_conv' if 'nash_conv' in static else 'sampled_nash_conv_lower_estimate'
    primary = at_point(audit[audit.selected], h, eps)
    labels = ['静态风险 ↓', '静态 NashConv ↓']
    lower_panels = '下排展示静态单方风险及 NashConv 的训练轨迹。'
    if 'coverage' in tables:
        lower_panels = '下排展示己方策略数和入库风险对手数。'
        static_key, conv = 'population_size', 'risk_size'
        labels = ['己方策略数', '风险对手数']
        bounds = []
        for (method, seed), part in tables['coverage'].groupby(['method', 'seed']):
            lo, value, hi = part[['lower', 'estimate', 'upper']].max()
            status = '确认超限' if lo > eps else '受测范围达标' if hi <= eps else '证据不足'
            bounds.append((NAMES[method], seed, len(part), f'{lo:.5f}', f'{value:.5f}', f'{hi:.5f}', status))
        board += table(['种群','种子','留出对手数','下界','最大退化估计','上界','判定'], bounds)
    board += table(['种群', *labels, '主要部署的在线审计收益 ↑'], [
        (NAMES[method], score(by_seed(block, static_key)), score(by_seed(block, conv)),
         score(by_seed(primary[primary.method.eq(method)
                               & primary['mode'].eq(PRIMARY.get(method, 'lp'))], 'heldout_return')))
        for method, block in static.groupby('method', sort=False)])

    board += ['### 收益—风险前沿', '',
              f'![约束前沿、可行覆盖率与静态审计曲线]({relative(folder / "frontier.png", base)})', '',
              '左上为知道评价目标收益时，种群能达到的潜在收益。右上为逐对手底线下的可行任务比例。'
              '这些底线按本阶段基准在评价风险库上的收益计算，基准本身可行。'
              + lower_panels + '下表的网格均值仅纳入该种子全部任务可行的情况。'
              '曲线面积对每个目标的 ε 网格用梯形法积分，目标和种子各自等权。', '',
              f'[矢量版前沿与静态审计图]({relative(folder / "frontier.pdf", base)})', '']
    final = final_rows(tables['frontier'])
    area = final.sort_values('epsilon').groupby(['method', 'seed', 'target_id']).apply(
        lambda d: np.trapezoid(d.oracle_return, d.epsilon)
        if d.feasible.all() and len(d) > 1 else np.nan, include_groups=False).rename('area').reset_index()
    complete = final[final.groupby(['method', 'seed']).feasible.transform('all')]
    contrast = paired_line(complete[complete.method.eq('dace')], complete[complete.method.eq('nash')],
                           'oracle_return')
    if contrast:
        board += [f'DACE 与 Nash-PSRO 的完整网格收益配对差为 {contrast}', '']
    board += table(['种群', '可行比例', '完整网格平均收益 ↑', '曲线面积 ↑'], [
        (NAMES[method], f'{by_seed(block, "feasible").mean():.1%}',
         score(block.groupby('seed').oracle_return.mean()[block.groupby('seed').feasible.all()]),
         score(area[area.method.eq(method)].groupby('seed').area.agg(lambda a: a.mean(skipna=False))))
        for method, block in final.groupby('method', sort=False)])

    board += ['### 未知对手适应', '',
              f'![独立风险库权衡与逐局表现]({relative(folder / "online.png", base)})', '',
              '左图每点是一个预算。横轴先取混合在各独立风险对手上的最低期望收益，再跨局平均。'
              '右图展示主要历史消融和相同部署下的种群对照。'
              '开局 4 局和切换后 4 局均使用单局平均回报。切换窗口只在观察到切换的对手上聚合。'
              'Oracle 遗憾按各配置记录的 ε 计算，适合在使用同一参考问题时比较。', '',
              f'[矢量版在线适应图]({relative(folder / "online.pdf", base)}) · '
              f'[全预算、全时域的累计收益和窗口统计]({relative(folder / "online_metrics.csv", base)}) · '
              f'[在线审计汇总 CSV]({relative(folder / "audit_metrics.csv", base)})', '']
    for horizon in horizons:
        board += [f'#### 每场 {horizon} 局', '']
        board += table(['种群 / 部署', '单局收益 ↑', '累计收益 ↑', '独立风险收益 ↑',
                        '开局 4 局 ↑', '切换后 4 局 ↑', 'Oracle 遗憾 ↓'], [
            (f'{NAMES[method]} / {MODES[mode]}',
             *[score(by_seed(block, metric)) for metric in ('mean_return', 'cumulative_return',
                 'independent_worst', 'first_4', 'post_switch_4', 'regret')])
            for (method, mode), block in at_point(summary, horizon, eps).groupby(['method','mode'], sort=False)])
    family = representative[(representative.method.eq('dace') & representative['mode'].isin(['lp', 'nash', 'no_history']))
                            | (representative.method.eq('nash') & representative['mode'].eq('lp'))]
    if len(family):
        board += ['#### 测试对手族的单局收益', '']
        board += table(['对手族', 'DACE GRU＋LP', 'DACE 无历史 LP', 'DACE 固定 Nash', 'Nash-PSRO＋在线 LP'], [
            (name,*[score(by_seed(group[group.method.eq(m) & group['mode'].eq(mode)], 'mean_return'))
                    for m, mode in [('dace','lp'),('dace','no_history'),('dace','nash'),('nash','lp')]])
            for name, group in family.groupby('family')])

    board += ['### 机制消融与成本', '',
              '下表的前沿增量来自训练日志。每个增量固定扩展前的风险库、目标与阈值。'
              '目标响应增量按新增行前后同一组任务的 LP 最优值计算。', '']
    board += ['### 在线元策略复核', '',
              '首手采用冻结基准。主方法从第二手开始逐手用历史预测收益求解 LP。'
              '失败时使用基准并记录原因。松弛量为各列收益减对应底线的最小值，仅约束冻结风险库。', '']
    rows = []
    for r in records:
        runs = summary[(summary.method == r['method']) & (summary.seed == r['seed']) &
                       (summary['mode'] == 'lp')]
        if runs.empty:
            continue
        tasks = [e for e in r['events'] if e['stage'] == 'adaptive_a' and e.get('mu') is not None]
        active = sum(e['mu_l1'] > 1e-9 for e in tasks)
        attempts, solved = int(runs.lp_attempts.sum()), int(runs.lp_solved.sum())
        rows.append((NAMES[r['method']], r['seed'], f'{active}/{len(tasks)}' if tasks else '—',
                     attempts, attempts - solved, f'{runs.min_slack.min():.2e}',
                     f'{runs.max_abs_dual_gap.max():.2e}', f'{runs.mean_support.mean():.2f}'))
    if rows:
        board += table(['方法', '种子', '离线非零乘子块', '在线求解次数', '回退次数', '最小松弛量',
                        '最大绝对对偶间隙', '平均正权重策略数'], rows)
    if 'online_risk' in tables:
        risk = tables['online_risk']
        deployed = risk[risk['mode'] == 'lp']
        if not deployed.empty:
            board += ['### 实际出场混合的完整博弈复核', '',
                      '每场包含首手。对局全部结束后，逐手独立计算基准与实际混合各自最坏收益之差，以及固定同一对手时最大的收益退化。'
                      '两列最大值分别在全部手中取最大值。越线按手计数，阈值为该行预算。'
                      '这里只检查单手分布，结果不参与决策。', '']
            board += table(['方法', '种子', '预算', '场长', '手数', '最大可利用度增幅', '增幅越线手数',
                            '最大逐对手退化', '退化越线手数'], [
                (NAMES[r.method], r.seed, r.epsilon, r.horizon, r.hands, f'{r.max_increase:.6f}',
                 r.violations, f'{r.max_loss:.6f}', r.loss_violations)
                for r in deployed.itertuples()])
    gains = gain_summary(records)
    if gains:
        board += table(['种群', '分支', '正贡献次数', '每次平均前沿增量'], gains)
    costs = pd.DataFrame(records)
    board += table(['种群', '己方 / 风险策略数', 'PPO 决策步 / 种子', '上下文前缀 / 种子',
                    '种群训练 GPU 小时合计', '在线评估局数合计'], [
        (NAMES[method], f'{b.A.min()}/{b.B.min()}', f'{b.steps.mean():,.0f}', f'{b.context.mean():,.0f}',
         f'{b.gpu_hours.sum():.3f}', f'{b.episodes.sum():,}') for method, b in costs.groupby('method', sort=False)])
    board += ['### 原始结果', '']
    for seed, runs in costs.groupby('seed'):
        board.append(f'- 种子 {seed}　' + ' · '.join(
            f'[{NAMES[row.method]}]({relative(row.path, base)}/)' for row in runs.itertuples()))
    if (Path(cfg['output_root']) / cfg['label'] / 'figures').is_dir():
        board.append(f'- [完整风险网格、逐局曲线及 1/4/8 局切换窗口 CSV]('
                     f'{relative(Path(cfg["output_root"]) / cfg["label"] / "figures", base)}/)')
    board += ['', f'运行环境为 {env["game"]}，OpenSpiel {env["open_spiel"]}，'
                  f'PyTorch {env["torch"]}，设备 {env["gpu"] or env["training_device"]}。', '']
    return board


def generate(configs, seeds=None, methods=None, wait=False, poll=60):
    roots = {Path(cfg['output_root']) for cfg in configs}
    if len(roots) != 1 or len({cfg['label'] for cfg in configs}) != len(configs):
        raise ValueError('Report requires unique benchmark labels and a common output root')
    root = roots.pop()
    grids = [list(expected_runs(cfg, seeds, methods)) for cfg in configs]
    grid = [entry for game in grids for entry in game]
    while pending := list(missing_results(grid)):
        if not wait:
            path, missing = pending[0]
            raise RuntimeError(f'{len(pending)} 组待完成，首组 {path} 缺少 {missing}')
        count = len(grid) - len(pending)
        print(f'{datetime.now(ZoneInfo("Asia/Shanghai")):%F %T} 报告等待实验完成，已完成 {count}/{len(grid)}',
              flush=True)
        time.sleep(poll)

    subset = any(set(seeds or cfg['seeds']) != set(cfg['seeds'])
                 or set(methods or cfg['methods']) != set(cfg['methods']) for cfg in configs)
    base = root if len(configs) > 1 else root / configs[0]['label']
    report = base / ('DACE_所选实验报告.md' if subset else 'DACE_实验报告.md')
    with lock(root / '.report.lock'):
        datasets = [load_runs(group) for group in grids]
        board = ['# DACE 实验报告', '',
                 f'生成时间 {datetime.now(ZoneInfo("Asia/Shanghai")):%Y-%m-%d %H:%M}（北京时间）。'
                 f'本报告范围内 {len(grid)} 组已完成，共 '
                 f'{sum(r["episodes"] for _, records in datasets for r in records):,} 局在线评估。', '',
                 '表格格式为均值 [95% 区间]（有效种子数）。先在每个训练种子内聚合对手，'
                 '再对种子均值计算双侧 t 区间。仅有一个种子的结果省略跨训练种子区间。'
                 '破折号表示相应指标没有可用样本。种子配对差按相同 seed 对齐后统计。', '']
        if root.name.endswith('_smoke'):
            board[2:2] = ['**小预算预览。** 这些测量用于验证报告与实验流程。', '']
        for cfg, (tables, records) in zip(configs, datasets):
            folder = root / cfg['label'] / ('report_figures_subset' if subset else 'report_figures')
            h = max(cfg['match_horizon'])
            eps = min((x for x in cfg['risk_grid'] if x > 0), default=0.)
            figures(tables, folder, h, eps)
            board.extend(markdown_game(cfg, tables, records, folder, base))
        write_text(report, '\n'.join(board))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--methods', choices=NAMES, nargs='+')
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--poll-seconds', type=int, default=300)
    args = parser.parse_args()
    if args.poll_seconds < 1:
        parser.error('--poll-seconds must be positive')
    print(generate([config(path) for path in args.config], args.seeds, args.methods,
                   wait=args.wait, poll=args.poll_seconds), flush=True)


if __name__ == '__main__':
    main()
