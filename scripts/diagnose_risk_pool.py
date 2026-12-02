"""Audit approximate- and exact-response coverage using frozen DACE pools in poker."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from dace.engine import Game
from dace.experiment import config, require_final
from dace.lp import frontier, nash
from dace.population import load_population
from scripts.train_candidates import ActorPolicy, audited_worst, sequence_payoffs


def diagnose(run, output, traces=None, epsilon=.025):
    cfg = config(run/'config_resolved.yaml')
    state = require_final(run, cfg)
    actors, rivals, targets, matrix, target_rewards, value = load_population(run)
    game = Game(cfg['game'], cfg['game_params'])
    gains, (flow, rhs) = sequence_payoffs(game, actors, rivals, matrix)
    flow = csr_matrix(flow)
    actors_by_id = {actor.policy_id: idx for idx, actor in enumerate(actors)}
    rivals_by_id = {actor.policy_id: idx for idx, actor in enumerate(rivals)}
    output.mkdir(parents=True, exist_ok=True)

    def response(weights):
        solution = linprog(gains @ weights, A_eq=flow, b_eq=rhs, bounds=(0, None),
                           method='highs', options={'primal_feasibility_tolerance': 1e-9,
                                                   'dual_feasibility_tolerance': 1e-9})
        if not solution.success:
            raise ArithmeticError(solution.message)
        return solution.fun, solution.x

    x_nash, _, restricted = nash(matrix)
    worst_nash, final_response = response(x_nash)
    wrapped = [ActorPolicy(game, actor) for actor in actors]
    if abs(audited_worst(game, wrapped, x_nash)-worst_nash) > 1e-8:
        raise ArithmeticError('Independent full-game best responses disagree')
    floor = min(value, restricted)-epsilon
    oracles = []
    nash_responses = []
    for line in (run/'oracle_log.jsonl').read_text().splitlines():
        event = json.loads(line)
        if event['stage'] != 'risk_b':
            continue
        weights = np.zeros(len(actors))
        weights[[actors_by_id[name] for name in event['opponents']]] = event['w']
        exact, plan = response(weights)
        nash_responses.append(plan)
        trained = weights @ matrix[:, rivals_by_id[event['policy_id']]]
        gap = float(trained-exact)
        if gap < -1e-8:
            raise ArithmeticError('An approximate response exceeded the full-game best response')
        oracles.append(dict(block=event['block'], source_version=event['matrix_version'],
                            trained_reply=trained, exact_reply=exact, ppo_br_gap=gap))
    pd.DataFrame(oracles).to_csv(output/'oracle_quality.csv', index=False)

    diverse_targets = [(target, rewards) for target, rewards in zip(targets, target_rewards.T)
                       if target.policy_id != 'target-uniform']
    count = min(len(nash_responses), len(diverse_targets))
    diverse_targets = diverse_targets[:count]
    diverse_plans = [
        response(frontier(matrix, rewards, floor)[0])[1] for _, rewards in diverse_targets
    ]
    experiments = {'original': [], 'final_nash': [final_response],
                   'nash': nash_responses[-count:], 'diverse': diverse_plans}
    banks = {}
    for name, plans in experiments.items():
        bank = np.column_stack([matrix, gains.T @ np.stack(plans).T]) if plans else matrix
        banks[name] = bank
        path = output/f'risk_bank_{name}.npz'
        tmp = path.with_suffix('.partial')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, M=bank, actor_ids=state['P'], original_rival_ids=state['Q'],
                                actor_hashes=[state['registry'][key]['sha256'] for key in state['P']],
                                training_targets=[obj.policy_id for obj, _ in diverse_targets],
                                epsilon=epsilon, seed=cfg['seed'], source_version=state['version'])
        tmp.replace(path)
    print(f'{state["version"]=} base Nash exploitability {value-worst_nash:.8f}, '
          f'mean PPO best-response error {np.mean([x["ppo_br_gap"] for x in oracles]):.8f}', flush=True)
    if traces is None:
        return
    frame = pd.read_parquet(traces)
    if 'mode' in frame:
        frame = frame[frame['mode'].eq('lp')]
    if 'horizon' in frame:
        frame = frame[frame.horizon.eq(64)]
    frame = frame[frame.opponent.isin(['fixed_A','fixed_B','fixed_call_often','fixed_uniform'])].copy()
    if frame.empty or frame.opponent.nunique() != 4:
        raise ValueError('Traces must contain four held-out fixed opponents')
    # Training is complete before any held-out trajectory is read. The added columns
    # are scored on identical old decisions, measuring risk coverage independently of deployment.
    weights, mapping = np.unique(np.stack(frame.mixture).round(12), axis=0, return_inverse=True)
    weights = weights / weights.sum(axis=1, keepdims=True)
    exact = np.asarray([response(x)[0] for x in weights])
    for idx in np.linspace(0, len(weights)-1, min(7,len(weights)), dtype=int):
        np.testing.assert_allclose(audited_worst(game, wrapped, weights[idx]), exact[idx], atol=1e-8, rtol=0)
    records = []
    for name, bank in banks.items():
        w = np.min(weights @ bank, axis=1)
        gap = w-exact
        if np.any(gap < -1e-8):
            raise ArithmeticError('Risk coverage gap is negative')
        for opponent, mask in [('all', np.full(len(frame),True))] + [
            (opp, frame.opponent.eq(opp).to_numpy()) for opp in sorted(frame.opponent.unique())
        ]:
            idx = mapping[mask]
            records.append(dict(bank=name, opponent=opponent, risk_columns=bank.shape[1],
                                episodes=len(idx), effective_floor=floor,
                                pool_worst=w[idx].mean(), exact_worst=exact[idx].mean(),
                                mean_uncovered_risk=gap[idx].mean(), max_uncovered_risk=gap[idx].max(),
                                detected_below_floor=np.mean(w[idx] < floor-1e-8),
                                truly_below_floor=np.mean(exact[idx] < floor-1e-8),
                                full_game_exploitability=value-exact[idx].mean(),
                                increment_vs_pool_nash=worst_nash-exact[idx].mean(),
                                max_increment_vs_pool_nash=worst_nash-exact[idx].min()))
    pd.DataFrame(records).to_csv(output/'coverage.csv', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--traces', type=Path)
    args = p.parse_args()
    diagnose(args.run, args.output, args.traces)
