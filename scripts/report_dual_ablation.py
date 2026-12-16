"""Summarize only complete matched triples. No training and no hyperparameter selection."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from dace.experiment import config


NAMES = {'target': '只练目标', 'fixed': '固定配比', 'dual': '对偶加权'}
PALETTE = ['#b76635', '#486aa1', '#008175']
INK = '#182e46'
TOL = 1e-8
mpl.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'font.size': 11,
                     'text.color': INK, 'axes.labelcolor': INK, 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#b2c3d0', 'svg.fonttype': 'path'})


def collect(root, cfg):
    rows = []
    sigma = cfg['relative']['sigma']
    for k in range(cfg['expansion_blocks']):
        for seed in cfg['seeds']:
            paths = [root / str(seed) / arm / f'{k:04d}.json' for arm in NAMES]
            if not all(path.is_file() for path in paths):
                continue
            triple = [json.loads(path.read_text()) for path in paths]
            for field in ['train_seed', 'target', 'sampled_hands', 'risks', 'w0']:
                if any(r[field] != triple[0][field] for r in triple):
                    raise ValueError(f'Unmatched {field} in {paths}')
            for arm, r in zip(NAMES, triple):
                if (r['seed'], r['block'], r['arm']) != (seed, k, arm):
                    raise ValueError('Checkpoint mismatch')
                stats = r['stats']
                if stats['actual_steps'] != cfg['br_steps'] + cfg['relative']['repair_steps']:
                    raise ValueError('Decision budget mismatch')
                counts = stats['opponent_counts']
                row = {key: val for key, val in r.items() if not isinstance(val, (list, dict))}
                for prefix, share in [('raw', 1.), ('mix', r['share']), ('final', r['share'] if r['kept'] else 0.)]:
                    for metric in ('gain', 'target', 'three', 'pool_loss', 'full_loss'):
                        row[prefix+'_'+metric] = share*r['raw_'+metric]
                row['final_risk'] = r['mix_risk'] if r['kept'] else 0.
                for prefix in ['raw', 'mix', 'final']:
                    for key in ['risk', 'pool_loss', 'full_loss']:
                        row[prefix+'_'+key+'_over'] = int(row[prefix+'_'+key] > sigma + TOL)
                row['risk_share'] = sum(counts[1:])/sum(counts)
                row['updates'] = len(r['dual'])
                row['steps'] = stats['actual_steps']
                row['seconds'] = stats['elapsed_seconds']
                rows.append(row)
    return pd.DataFrame(rows)


METRICS = ['raw_risk_over', 'raw_gain', 'raw_three', 'raw_target', 'raw_risk',
           'raw_pool_loss_over', 'raw_full_loss_over', 'raw_pool_loss', 'raw_full_loss',
           'risk_share', 'share', 'kept', 'mix_risk_over', 'mix_gain', 'final_gain', 'final_risk_over']


def differences(d):
    index = ['seed', 'block', 'target']
    parts = []
    for arm in NAMES:
        g = d[d.arm == arm].set_index(index)[METRICS].astype(float)
        parts.append(g)
    return pd.concat([(parts[2]-parts[i]).assign(against=arm).reset_index()
                      for i, arm in enumerate(['target', 'fixed'])], ignore_index=True)


def save(fig, out, name):
    for ext in ['png', 'svg']:
        fig.savefig(out / (name+'.'+ext), dpi=155, bbox_inches='tight', pad_inches=.26)
    plt.close(fig)


def charts(d, pairs, out, sigma, status):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharex=True, sharey=True, layout='constrained')
    fig.suptitle('原始策略的风险与收益    |    '+status, fontsize=17, weight='bold')
    for ax, (arm, label), color in zip(axes, NAMES.items(), PALETTE):
        sub = d[d.arm == arm]
        ax.axhline(0, color='#91a1b0', lw=1)
        ax.axvline(sigma, color='#ae3925', ls='--', lw=1.4)
        ax.scatter(sub.raw_risk, sub.raw_gain, c=color, s=35, alpha=.72, lw=.5,
                   edgecolors='white', zorder=3)
        ax.set_title(f'{label}    超限 {sub.raw_risk_over.sum()}/{len(sub)}', pad=12)
        ax.set_xlabel(f'可利用度增幅（虚线为 {sigma:g}）')
        ax.grid(color='#dde6ef', lw=.6)
    axes[0].set_ylabel('四类固定对手平均收益增量')
    save(fig, out, 'risk_return')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True, layout='constrained')
    fig.suptitle('同一候选换用对偶加权后，风险和收益怎样变化    |    '+status, fontsize=16, weight='bold')
    for ax, arm in zip(axes, ['target', 'fixed']):
        g = pairs[pairs.against == arm]
        ax.axvline(0, color='#8195a5', lw=1.)
        ax.axhline(0, color='#8195a5', lw=1.)
        for i, (seed, part) in enumerate(g.groupby('seed')):
            ax.scatter(-part.raw_risk, part.raw_gain, color=PALETTE[i % 3], s=32, alpha=.7,
                       edgecolors='white', lw=.45, label=f'种子 {seed}')
        ax.set_title('对照组为'+NAMES[arm], pad=10)
        ax.set_xlabel('风险降低量（对照减对偶）')
        ax.legend(frameon=False, fontsize=9, loc='best', ncol=3)
        ax.grid(color='#dde6ef', lw=.6)
    axes[0].set_ylabel('收益变化（对偶减对照）')
    save(fig, out, 'paired')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    fig.suptitle('混合与审核如何改变组间差距    |    '+status, fontsize=16, weight='bold')
    for ax, metric, title in zip(axes, ['gain', 'risk_over'], ['四类平均收益增量', '可利用度超限率']):
        for i, (arm, label) in enumerate(NAMES.items()):
            g = d[d.arm == arm]
            values = [g[stage+'_'+metric].mean() for stage in ['raw', 'mix', 'final']]
            ax.bar(np.arange(3)+(i-1)*.24, values, .22, color=PALETTE[i], label=label)
        ax.set_xticks(range(3), ['原始', '混合后', '审核后退回基准'])
        ax.axhline(0, color='#8195a5', lw=1.)
        ax.set_title(title, pad=10)
        if metric == 'risk_over':
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
        ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.1))
    save(fig, out, 'stages')


def report(root):
    root = Path(root)
    cfg = config(root / 'config_resolved.yaml')
    d = collect(root, cfg)
    if d.empty:
        print('No complete triples yet.')
        return
    sigma = cfg['relative']['sigma']
    out = root / 'report'
    out.mkdir(exist_ok=True)
    n, total = len(d)//3, len(cfg['seeds'])*cfg['expansion_blocks']
    status = ('短程测试' if 'smoke' in str(root) else '正式完成' if n == total else '进行中')
    status += f'  {n}/{total} 组配对'
    pairs = differences(d)
    d.to_csv(out/'actors.csv', index=False)
    pairs.to_csv(out/'paired.csv', index=False)
    by_seed = pairs.groupby(['against', 'seed'])[METRICS].mean().reset_index()
    by_seed.to_csv(out/'paired_by_seed.csv', index=False)
    d.groupby(['seed', 'arm'])[METRICS].mean().to_csv(out/'by_seed.csv')
    d.groupby(['seed', 'target', 'arm'])[METRICS].mean().to_csv(out/'by_target.csv')
    charts(d, pairs, out, sigma, status)
    lines = ['# 对偶加权是否优于只练目标', '', '**'+status+'**', '',
             '只统计三组都保存成功的相同种子、相同目标、相同轮次。未完成时不判断优劣。', '',
             '## 原始策略', '',
             f'每组 {n} 个策略，每个训练 {int(d.steps.iloc[0]):,} 步。全部收益均为相对本种子热启动基准的每手增量。门槛为 {sigma:g}。', '',
             '| 训练方式 | 可利用度超限 | 平均增幅 | 增幅95%分位 | 四类收益 | 去均匀后三类收益 | 指定目标收益 | 风险对手训练占比 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm, label in NAMES.items():
        g = d[d.arm == arm]
        lines.append(f'| {label} | {g.raw_risk_over.sum()}/{n} | {g.raw_risk.mean():+.5f} | '
                     f'{g.raw_risk.quantile(.95):+.5f} | {g.raw_gain.mean():+.5f} | {g.raw_three.mean():+.5f} | '
                     f'{g.raw_target.mean():+.5f} | {g.risk_share.mean():.1%} |')
    lines += ['', '![原始策略分布](risk_return.png)', '', '## 配对变化', '',
              '表中均为对偶减对照。超限率下降、收益上升才同时有利。图的横轴取相反数，右上角表示风险下降且收益增加。', '',
              '| 对照 | 种子 | 配对数 | 超限率变化 | 四类收益变化 | 三类收益变化 | 指定目标收益变化 | 库内最大退化变化 |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm, group in pairs.groupby('against', sort=False):
        for seed, g in [('汇总', group), *group.groupby('seed')]:
            lines.append(f'| {NAMES[arm]} | {seed} | {len(g)} | {g.raw_risk_over.mean()*100:+.2f} 个百分点 | '
                         f'{g.raw_gain.mean():+.5f} | {g.raw_three.mean():+.5f} | {g.raw_target.mean():+.5f} | '
                         f'{g.raw_pool_loss.mean():+.5f} |')
    lines += ['', '![配对差值](paired.png)', '', '## 同一套校准和审核', '',
              '| 训练方式 | 原始库内退化超限 | 原始全局退化超限 | 平均保留份额 | 混合后收益 | 混合后可利用度超限 | 审核通过 | 退回基准后收益 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm, label in NAMES.items():
        g = d[d.arm == arm]
        lines.append(f'| {label} | {g.raw_pool_loss_over.sum()} | {g.raw_full_loss_over.sum()} | '
                     f'{g.share.mean():.1%} | {g.mix_gain.mean():+.5f} | {g.mix_risk_over.sum()} | '
                     f'{g.kept.sum()}/{n} | {g.final_gain.mean():+.5f} |')
    lines += ['', '![各阶段](stages.png)', '',
              '退回基准时，未通过项的增量记为零，分母不变。这里没有训练历史选择器。', '',
              '## 如何判断', '',
              '先比较原始超限率和四类收益。若其中一项改善而另一项变差，应报告代价。再看去掉均匀对手的结果和各个种子的方向。'
              '仅优于只练目标，仍无法区分动态调权和接触风险对手的作用。固定配比只是一个预设参照。', '',
              '库内退化是同一对手面前相对基准的最大损失。全局退化把对手扩展到完整博弈。可利用度增幅比较两套策略各自的最坏收益。'
              '三个指标分别计算。所有精确结果仅用于事后评估。', '',
              '完整记录见 [候选明细](actors.csv)、[配对差值](paired.csv)、[分种子差值](paired_by_seed.csv) 和 [分目标结果](by_target.csv)。']
    (out/'报告.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Report updated: {n}/{total}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs_dual_ablation')
    report(parser.parse_args().root)
