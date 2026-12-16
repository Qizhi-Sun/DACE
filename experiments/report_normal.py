"""Verify Leduc runs and publish the normal deployment experiment."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from dace.experiment import write_text
from dace.evaluation import as_csv
from scripts.report_style import REPORT_STYLE
from experiments.warmstart_reference import reference

SEEDS = (11, 22, 33)
MODES = {'baseline': '原版 DACE', '0': '离线审核 · 零增幅', '0.005': '离线审核 · 允许 0.005'}
LABELS = {
    'fixed_A': '偏加注', 'fixed_B': '偏弃牌', 'fixed_call_often': '偏跟注', 'fixed_uniform': '均匀随机',
    'exact_nash': '完整 Nash', 'A_to_B': '偏加注→偏弃牌', 'B_to_A': '偏弃牌→偏加注',
    'nash_standard': '标准 Nash-PSRO', 'selfplay': 'PPO 自博弈',
}
FIXED = tuple(key for key in LABELS if key.startswith('fixed_'))


def load(path, mode, seed):
    setting = json.loads((path/'settings.json').read_text())
    hands = pd.read_parquet(path/'match_returns.parquet', columns=[
        'opponent', 'match', 'episode', 'expected_return', 'pool_nash', 'risk_delta', 'gain', 'exploitability'])
    if (setting['seed'], setting['matches'], setting['horizon']) != (seed, 128, 64):
        raise ValueError(f'Unexpected seed or evaluation budget at {path}')
    if (set(hands.opponent) != set(LABELS) or
            len(hands) != 128*64*len(LABELS) or hands.duplicated(['opponent','match','episode']).any()
            or set(hands.match) != set(range(128)) or set(hands.episode) != set(range(1, 65))):
        raise ValueError(f'Incomplete experiment grid at {path}')
    if not np.allclose(hands.gain, hands.expected_return-hands.pool_nash, atol=1e-10, rtol=0):
        raise ValueError(f'Invalid comparison at {path}')
    if mode in ('0', '0.005'):
        if hands.risk_delta.max() > float(mode)+1e-9:
            raise ValueError(f'Risk ceiling exceeded at {path}')
    summary = pd.read_csv(path/'summary.csv').set_index('opponent')
    if not summary.index.is_unique or set(summary.index) != set(LABELS):
        raise ValueError(f'Incomplete opponent summary at {path}')
    np.testing.assert_allclose(summary.gain, hands.groupby('opponent').gain.mean().reindex(summary.index))
    np.testing.assert_allclose(summary.max_delta, hands.groupby('opponent').risk_delta.max().reindex(summary.index), atol=1e-12)
    by_hand, warm_risk = reference(setting['run'], seed, tuple(sorted(setting['learned'].items())))
    for opponent, rows in hands.groupby('opponent'):
        hands.loc[rows.index, 'warm_nash'] = np.asarray(by_hand[opponent])[rows.episode.to_numpy()-1]
    hands['gain'] = hands.expected_return - hands.warm_nash
    hands['risk_delta'] = hands.exploitability - warm_risk
    grouped = hands.groupby('opponent')
    summary = summary.rename(columns={'pool_nash': 'stage2_nash', 'baseline_risk': 'stage2_nash_risk'})
    summary['warm_nash'] = grouped.warm_nash.mean()
    summary['gain'] = grouped.gain.mean()
    summary['risk_delta'] = grouped.risk_delta.mean()
    summary['max_delta'] = grouped.risk_delta.max()
    summary['baseline_risk'] = warm_risk
    windows = hands[hands.opponent.isin(['A_to_B','B_to_A']) & hands.episode.between(17,20)]
    return summary.assign(mode=mode, seed=seed), windows.groupby('opponent').gain.mean()


def row(frame):
    fixed = frame.loc[list(FIXED)]
    return fixed.gain.mean(), fixed.risk_delta.mean(), frame.max_delta.max()


def save(fig, root, filename):
    for ext in ('png','svg'):
        fig.savefig(root/f'{filename}.{ext}', dpi=165)
    plt.close(fig)


@plt.rc_context(REPORT_STYLE)
def figures(root, aggregate, coverage):
    fixed = aggregate.loc[aggregate.opponent.isin(FIXED)]
    fig, ax = plt.subplots(figsize=(9, 4.7), layout='constrained')
    for i, (key,label) in enumerate(MODES.items()):
        values = fixed[fixed['mode'].eq(key)].set_index('opponent').loc[list(FIXED)]
        ax.bar(np.arange(4)+(i-1)*.25, values.gain, width=.22, label=label)
    ax.set(title='固定对手的收益增量', ylabel='相对第一阶段固定 Nash 的单局期望收益增量',
           xticks=np.arange(4), xticklabels=[LABELS[k] for k in FIXED])
    ax.grid(False,axis='x')
    ax.axhline(0,color='#555555',linewidth=.8)
    ax.legend()
    save(fig,root,'fixed_gains')

    fig, ax = plt.subplots(figsize=(8,4.7),layout='constrained')
    for key,label in MODES.items():
        values = fixed[fixed['mode'].eq(key)]
        ax.scatter(values.risk_delta.mean(),values.gain.mean(),s=70,label=label)
    ax.set(title='收益与可利用度', xlabel='相对第一阶段固定 Nash 的平均单局可利用度增量',
           ylabel='相对第一阶段固定 Nash 的单局期望收益增量')
    ax.legend()
    save(fig,root,'return_risk')

    fig, ax = plt.subplots(figsize=(8,4.7),layout='constrained')
    keys = ['original','final_nash','nash','diverse']
    ax.bar(np.arange(4),coverage.loc[keys,'mean_uncovered_risk'], color='C0')
    ax.set(title='风险库对同一批部署混合的漏估', ylabel='平均漏估的单局可利用度',
           xticks=np.arange(4),xticklabels=['原风险库','最终 Nash\n+ 1 条','历史 Nash\n+ 16 条','多种部署混合\n+ 16 条'])
    ax.grid(False,axis='x')
    save(fig,root,'coverage')


def publish(root):
    runs = {}
    windows = {}
    for mode in MODES:
        for seed in SEEDS:
            runs[mode,seed], windows[mode,seed] = load(root/'eval'/str(seed)/mode,mode,seed)
    joined = pd.concat(runs.values()).reset_index()
    aggregate = joined.groupby(['mode','opponent'], as_index=False).mean(numeric_only=True)
    aggregate['max_delta'] = joined.groupby(['mode','opponent']).max_delta.max().reindex(
        pd.MultiIndex.from_frame(aggregate[['mode','opponent']])).to_numpy()
    as_csv(joined, root/'comparison_by_seed.csv')
    as_csv(aggregate.drop(columns='seed'), root/'comparison_mean.csv')
    choices = pd.read_csv(root/'choice.csv')
    if len(choices) != 18 or choices.duplicated(['seed','opponent']).any():
        raise ValueError('Incomplete candidate selection diagnostic')
    refs = joined[joined['mode'].eq('0')][['seed','opponent','warm_nash','stage2_nash']]
    choices = choices.merge(refs, on=['seed','opponent'], how='left', validate='one_to_one')
    np.testing.assert_allclose(choices.pool_nash, choices.stage2_nash, atol=1e-9, rtol=0)
    choices['static_gain_vs_warm'] = choices.static_mean_training - choices.warm_nash
    choices['adaptive_gain_vs_warm'] = choices.adaptive - choices.warm_nash
    as_csv(choices.drop(columns=['pool_nash','static_gain_vs_pool','adaptive_gain_vs_pool']), root/'choice_vs_warm.csv')
    fixed_choice = choices[choices.opponent.isin(FIXED)]
    dirs = {n: root/'rounds'/f'diagnosis{n}' for n in (16,32)}
    oracle = {n: pd.read_csv(p/'oracle_quality.csv').ppo_br_gap.mean() for n,p in dirs.items()}
    coverage = {n: pd.read_csv(p/'coverage.csv').query("opponent == 'all'").set_index('bank')
                for n,p in dirs.items()}
    rounds32,_ = load(dirs[32]/'online','rounds32',11)
    banks = {name: load(root/'ablation'/name,name,11)[0] for name in ('nash','diverse')}
    contrasts = pd.concat([rounds32.assign(variant='32blocks'), *[
        frame.assign(variant=name) for name,frame in banks.items()]]).reset_index()
    as_csv(contrasts, root/'ablations_vs_warm.csv')
    figures(root,aggregate,coverage[16])

    strict = np.array([row(runs['0',seed])[0] for seed in SEEDS])
    margin = t.ppf(.975,len(SEEDS)-1)*strict.std(ddof=1)/np.sqrt(len(SEEDS))
    risk_max = {key: max(row(runs[key,seed])[2] for seed in SEEDS) for key in MODES}
    lines = [
        '# DACE 正常部署复测 · 相对第一阶段固定 Nash',
        '',
        f'原零增幅审核方案对四类固定对手的平均收益增量为 **{strict.mean():+.4f}**，'
        f'九类条件下最大单局可利用度增量为 **{risk_max["0"]:+.5f}**。负的风险增量表示比热启动 Nash 更难被利用。',
        '',
        'Leduc 先手，训练种子 11、22、33。每种部署对每个对手打 128 场，每场 64 局。'
        '九个对手条件包括四类固定打法、完整 Nash、双向第 17 局变招、冻结的种子 11 标准 Nash-PSRO 和 PPO 自博弈。'
        '三种部署合计 663,552 局。下表的收益为归一化单局期望收益增量，对照取同种子第一阶段第 4 轮结束时 5 × 5 收益矩阵的固定 Nash。'
        '各部署的训练和对局轨迹沿用原实验，零增幅与 0.005 是候选相对第二阶段 Nash 的原审核预算。',
        '',
        '## 完成情况',
        '',
        f'逐局记录核验日期为 {datetime.now(ZoneInfo("Asia/Shanghai")):%Y-%m-%d}。'
        f'主评估已完成 {len(runs)} 组。种子 11 的 32 块续训评估和两种风险库扩充评估也已完成，'
        f'这三组对照另计 {3 * len(LABELS) * 128 * 64:,} 局。',
        '',
        '| 训练种子 | 原版收益增量 | 零增幅方案收益增量 | 允许增加 0.005 的收益增量 |',
        '| --- | ---: | ---: | ---: |',
        *['| ' + str(seed) + ' | ' + ' | '.join(f'{row(runs[mode,seed])[0]:+.4f}' for mode in MODES) + ' |'
          for seed in SEEDS],
        '',
        '以上逐种子收益均对四类固定对手等权平均。',
        '',
        '## 收益和真实风险',
        '',
        '| 部署 | 固定对手平均收益增量 | 固定对手平均可利用度增幅 | 全部九种条件的最大增幅 |',
        '| --- | ---: | ---: | ---: |',
    ]
    for mode,label in MODES.items():
        values = np.array([row(runs[mode,seed]) for seed in SEEDS])
        mean_risk = values[:,1].mean()
        risk_text = '0.0000' if abs(mean_risk) < .00005 else f'{mean_risk:.4f}'
        lines.append(f'| {label} | {values[:,0].mean():+.4f} | {risk_text} | {risk_max[mode]:.8f} |')
    lines += ['', '| 种子 | 第一阶段 Nash 可利用度 | 第二阶段 Nash 可利用度 | 第二阶段固定 Nash 对四类固定对手的收益增量 |',
              '| --- | ---: | ---: | ---: |']
    for seed in SEEDS:
        fixed = runs['baseline', seed].loc[list(FIXED)]
        lines.append(f'| {seed} | {fixed.baseline_risk.iloc[0]:.5f} | {fixed.stage2_nash_risk.iloc[0]:.5f} | '
                     f'{(fixed.stage2_nash-fixed.warm_nash).mean():+.4f} |')
    details = aggregate[aggregate['mode'].eq('0')].set_index('opponent')
    lines.extend([
        '', '![收益与可利用度](return_risk.png)', '',
        '![固定对手收益](fixed_gains.png)', '',
        '零增幅方案各训练种子的固定对手平均增量为 '
        + '、'.join(f'{x:+.4f}' for x in strict)
        + f'。以训练种子为单位的 95% t 区间为 [{strict.mean()-margin:+.4f}, {strict.mean()+margin:+.4f}]。',
        '',
        '| 对手 | 零增幅方案的单局期望收益增量 |',
        '| --- | ---: |',
    ])
    lines.extend(f'| {label} | {details.loc[key,"gain"]:+.4f} |' for key,label in LABELS.items())
    switch = pd.concat([windows['0',seed] for seed in SEEDS],axis=1).mean(axis=1)
    lines.extend([
        '',
        f'变招后前 4 局，先加注后弃牌为 {switch["A_to_B"]:+.4f}，反向为 {switch["B_to_A"]:+.4f}。'
        '增量按变招后的实际对手计算。',
        '',
        '## 轮数与风险对手生成',
        '',
        '| 原版部署，种子 11 | 固定对手平均收益增量 | 固定 Nash 本身的可利用度 | 固定对手上的 DACE 平均可利用度 | 全部条件最大增幅 | 训练风险响应的平均最佳响应差距 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for n,run in [(16,runs['baseline',11]),(32,rounds32)]:
        lines.append(f'| {n} 块 | {row(run)[0]:+.4f} | {run.baseline_risk.iloc[0]:.5f} | {run.loc[list(FIXED)].risk.mean():.5f} | {run.max_delta.max():.5f} | {oracle[n]:.5f} |')
    lines.extend([
        '',
        '16 块使用 560 万次受训方决策，32 块使用 1,040 万次。32 块沿同一检查点接着训练，重训收益预测器。'
        '两次训练使用同一个热启动对照。'
        '近似响应差距用每个 B 的原始训练目标衡量，因此单独检验了 PPO 是否学到它被要求学习的反制。',
        '',
        '![风险库漏估](coverage.png)',
        '',
        '| 风险库方案，种子 11 | 同一批旧混合的平均漏估 | 重跑后固定对手收益增量 | 重跑后全部条件最大风险增幅 |',
        '| --- | ---: | ---: | ---: |',
    ])
    for name,label,run in [
        ('original','原风险库',runs['baseline',11]),('nash','加 16 个历史 Nash 精确反制',banks['nash']),
        ('diverse','加 16 个训练目标混合的精确反制',banks['diverse']),
    ]:
        benefit,_,peak = row(run)
        lines.append(f'| {label} | {coverage[16].loc[name,"mean_uncovered_risk"]:.5f} | {benefit:+.4f} | {peak:.5f} |')
    lines.extend([
        '',
        '两种 16 列扩充使用同样数量的精确反制。多目标方案对同一批部署混合漏估更少。重跑时，新风险库同时改变池内 Nash 和部署底线，'
        '所以重跑结果包含底线变化的影响。对最初 16 块，三者底线依次为 −0.03159、−0.04806、−0.03529。'
        '此处两种扩充的评价基准均为第一阶段固定 Nash。',
        '',
        '## 多少收益来自按历史选混合',
        '',
        f'固定使用训练任务平均收益最高的安全混合，四类测试收益增量为 **{fixed_choice.static_gain_vs_warm.mean():+.4f}**。'
        f'同一候选库中按历史选择额外带来 **{fixed_choice.adaptive_minus_static.mean():+.4f}**。'
        f'如果事先知道对手并挑选库内最佳混合，还可再提高 **{fixed_choice.oracle_minus_adaptive.mean():+.4f}**。'
        '最后一项使用测试对手身份作事后分析。',
        '',
        '## 数据与图表',
        '',
        '[逐种子汇总](comparison_by_seed.csv) · [跨种子汇总](comparison_mean.csv) · [候选选择诊断](choice_vs_warm.csv) · '
        '[16 块风险库覆盖](rounds/diagnosis16/coverage.csv) · [续训与风险库对照](ablations_vs_warm.csv)',
        '',
        '[固定对手收益 SVG](fixed_gains.svg) · [收益与可利用度 SVG](return_risk.svg) · [风险库覆盖 SVG](coverage.svg)',
        '',
    ])
    write_text(root/'报告.md','\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('outputs/normal_deploy'))
    publish(parser.parse_args().root)
