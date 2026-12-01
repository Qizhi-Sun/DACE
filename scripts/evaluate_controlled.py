"""Evaluate a frozen poker run against equilibrium, fixed, and calibrated switch opponents."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dace.context import load_context
from dace.controlled import opponent_suite, SWITCH_EPISODE, switch_effects
from dace.engine import Game
from dace.evaluation import as_csv, eval_matches, factory
from dace.experiment import config, json_file, lock, require_final, write_text
from dace.population import load_population
from scripts.report_style import REPORT_STYLE


PAIRED_CASES = ('fixed_A', 'fixed_B', 'A_to_B', 'B_to_A')


def checksum(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


@plt.rc_context(REPORT_STYLE)
def controlled_plot(curve, path, horizon):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained', sharey=True)
    for ax, direction, destination in zip(axes, ('A_to_B', 'B_to_A'), ('fixed_B', 'fixed_A')):
        traces = curve[curve.horizon.eq(horizon) & curve.opponent.isin([direction, destination])]
        for (mode, opponent), data in traces.groupby(['mode', 'opponent']):
            if mode not in ('lp', 'nash'):
                continue
            color = 'C0' if mode == 'lp' else 'C1'
            line = '-' if opponent == direction else '--'
            ax.plot(data.episode, data.expected_return, line, color=color, label=f'{mode} / {opponent}')
        ax.set(title=direction.replace('_to_', ' → '), xlabel='Hand')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Expected normalized return')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(output, settings, calibration, stats, effects, horizons):
    lines = ['# DACE 受控对手测试', '',
             f'{calibration["game"]}，训练种子 {settings["seed"]}，种群 {settings["method"]}。'
             f'每种条件每个时域 {settings["matches"]} 场。GRU＋LP 风险预算 {settings["epsilon"]:g}。', '',
             '## 对手为什么这样配', '',
             f'A 为 `{calibration["A"]}`，B 为 `{calibration["B"]}`。'
             f'校准时给两套应对相同的风险预算 ε={calibration["calibration_epsilon"]:g}，'
             '并用独立响应策略库选择应对。'
             f'对 A 和对 B 用错应对时，得分分别少 {calibration["wrong_response_loss"]["against_A"]:.4f} '
             f'和 {calibration["wrong_response_loss"]["against_B"]:.4f}。', '',
             f'纳什对手来自完整博弈树，双方策略的 NashConv 为 {calibration["nash_conv"]:.2g}，'
             f'己方理论博弈价值为 {calibration["game_value"]:.6f}。', '',
             '## 纳什与固定打法', '',
             '纳什对手用于测保底表现。固定打法用于测可持续利用的收益。'
             '实际收益是对局得分。期望收益是每局选定组合针对当时真实对手的精确单局期望，再跨局平均。', '',
             '| 场长 | 对手 | 部署 | 实际单局收益 | 期望单局收益 | 与博弈价值的缺口 |',
             '| --- | --- | --- | ---: | ---: | ---: |']
    for row in stats[~stats.opponent.isin(['A_to_B','B_to_A'])].itertuples():
        gap = '—' if pd.isna(row.equilibrium_gap) else f'{row.equilibrium_gap:.4f}'
        lines.append(f'| {row.horizon} | {row.opponent} | {row.mode} | {row.reward:.4f} | '
                     f'{row.expected_return:.4f} | {gap} |')
    lines += ['', '## 突然变招后多久恢复', '',
              '切换从第 17 局开始，程序不会提前告知受测模型。'
              'A→B 与始终 B 比，B→A 与始终 A 比。差值为切换组减去固定组。'
              '负值表示此前的对局经历使同一个后半程对手更难应付。'
              '切换当局还没有见到新打法。第 17–20 局和第 21–24 局分开报告。', '',
              '| 場长 | 切换 | 部署 | 第 17 局差值 | 第 17–20 局差值 | 第 21–24 局差值 |',
              '| --- | --- | --- | ---: | ---: | ---: |']
    for (horizon, direction, mode), group in effects.groupby(['horizon','direction','mode']):
        delta = group.set_index('window').expected_delta
        lines.append(f'| {horizon} | {direction} | {mode} | {delta["switch_hand"]:.4f} | '
                     f'{delta["first_4"]:.4f} | {delta["next_4"]:.4f} |')
    for horizon in horizons:
        lines += ['', f'![每场 {horizon} 局的切换与固定对照](switch_{horizon}.png)']
    lines += ['', '本报告对应一个训练种子。切换组与固定组共享每场的初始化及发牌种子。配对由独立校准确定。', '',
              '[对手校准](calibration.json) · [全部收益](summary.csv) · [切换窗口](switch_effects.csv) · '
              '[逐局均值](curve.csv) · [原始逐局表](match_returns.parquet)', '']
    write_text(output / '报告.md', '\n'.join(lines))


def run_controlled(run, *, matches=None, horizons=None, epsilon=None, device=None):
    cfg = config(run / 'config_resolved.yaml')
    state = require_final(run, cfg)
    matches = cfg['test_matches'] if matches is None else matches
    horizons = sorted(set(horizons or cfg['match_horizon']))
    epsilon = min((e for e in cfg['risk_grid'] if e > 0), default=0.) if epsilon is None else epsilon
    if matches < 1 or min(horizons) < SWITCH_EPISODE + 7 or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError('Use at least one match, horizons of at least 24 and a finite nonnegative epsilon.')
    device = device or cfg['device']
    torch.set_num_threads(cfg.get('torch_threads', 1))
    game = Game(cfg['game'], cfg['game_params'])
    cases, opponents, calibration = opponent_suite(game)
    P, _, _, M, _, ref = load_population(run, state['version'])
    needs_model = cfg['method'] not in ('selfplay', 'uniform')
    model_path = run / 'context.pt'
    model = load_context(game, P, dict(cfg, device=device), run) if needs_model else None
    modes = ['nash', 'no_history', 'lp'] if needs_model else [cfg['method']]
    settings = dict(matches=matches, horizons=horizons, epsilon=epsilon, seed=cfg['seed'],
                    method=cfg['method'], device=str(device), population_version=state['version'],
                    actor_hashes=[state['registry'][actor.policy_id]['sha256'] for actor in P],
                    context_sha256=checksum(model_path) if model is not None else None, protocol=2)
    horizon_label = '-'.join(map(str, horizons))
    output = (run / 'controlled' / f'v{settings["protocol"]}'
              / f'H{horizon_label}_eps{epsilon:g}_matches{matches}_{str(device).replace(":", "")}')
    output.mkdir(parents=True, exist_ok=True)
    with lock(output / '.lock'):
        manifest = output / 'config.json'
        if manifest.exists() and json.loads(manifest.read_text()) != settings:
            raise ValueError(f'Saved controlled results at {output} refer to a different population or protocol.')
        json_file(manifest, settings)
        json_file(output / 'calibration.json', calibration)
        if (output / '报告.md').exists():
            return output
        lookup = {b.policy_id: np.array([game.exact_tree.evaluate(a, b)[0] for a in P]) for b in opponents}
        risk = lookup['controlled_nash'][:, None]
        independent = np.column_stack([lookup[b.policy_id] for b in opponents])
        parts = []
        for horizon in horizons:
            for mode in modes:
                budget = 0. if mode in ('nash', 'selfplay', 'uniform') else epsilon
                make = factory(P, M, ref, model, mode, budget)
                for case in cases:
                    part = output / f'part_{mode}_{horizon}_{case.identity}.parquet'
                    parts.append(part)
                    if part.exists():
                        continue
                    seed_key = 'controlled-switch-pair' if case.identity in PAIRED_CASES else f'controlled-{case.identity}'
                    frame = next(eval_matches(game, P, [case], lookup, risk, independent,
                                              calibration['game_value'], dict(cfg, test_matches=matches),
                                              mode, budget, horizon, make, match_seed_key=seed_key))
                    mixtures = np.stack(frame.mixture.to_numpy())
                    expected = mixtures @ lookup[case.first.policy_id]
                    if case.second is not None:
                        switched = frame.episode.ge(SWITCH_EPISODE).to_numpy()
                        expected[switched] = mixtures[switched] @ lookup[case.second.policy_id]
                    frame['expected_return'] = expected
                    partial = part.with_suffix('.partial')
                    frame.to_parquet(partial, index=False)
                    partial.replace(part)
                    print(f'{game.name} {mode} H={horizon} {case.identity} complete', flush=True)

        draws = pd.concat([pd.read_parquet(part) for part in parts], ignore_index=True)
        group = ['mode', 'epsilon', 'horizon', 'opponent']
        metrics = ['reward', 'expected_return']
        stats = draws.groupby(group, as_index=False)[metrics].mean()
        stats['equilibrium_gap'] = (calibration['game_value'] - stats.expected_return).where(
            stats.opponent.eq('exact_nash'))
        effects = switch_effects(draws)
        expected_draws = draws.drop(columns='reward').rename(columns={'expected_return': 'reward'})
        exact_effects = switch_effects(expected_draws).rename(columns={'delta':'expected_delta'})
        keys = ['direction', 'destination', 'window', 'mode', 'epsilon', 'horizon']
        effects = effects.merge(exact_effects[keys + ['expected_delta']], on=keys, validate='one_to_one')
        curve = draws.groupby(group + ['episode'], as_index=False)[metrics].mean()
        as_csv(stats, output / 'summary.csv')
        as_csv(effects, output / 'switch_effects.csv')
        as_csv(curve, output / 'curve.csv')
        merged = output / 'match_returns.partial'
        draws.to_parquet(merged,index=False)
        merged.replace(output / 'match_returns.parquet')
        for horizon in horizons:
            controlled_plot(curve, output / f'switch_{horizon}.png', horizon)
        write_report(output, settings, calibration, stats, effects, horizons)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--matches', type=int)
    parser.add_argument('--horizon', type=int, nargs='+')
    parser.add_argument('--epsilon', type=float)
    parser.add_argument('--device')
    args = parser.parse_args()
    print(run_controlled(args.run, matches=args.matches, horizons=args.horizon,
                         epsilon=args.epsilon, device=args.device))


if __name__ == '__main__':
    main()
