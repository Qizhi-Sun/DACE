"""Offline safe response population and a history-only selector in two-player Leduc."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyspiel
from open_spiel.python.algorithms import sequence_form_utils as seq
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from dace.controlled import opponent_suite
from dace.engine import Game, _batch_probs
from dace.experiment import config, require_final
from dace.population import load_population
from dace.lp import sequence_equilibrium
from scripts.train_candidates import actor_sequences


def public_paths(game, ids):
    """A terminal path has probability chance * A realization * B realization."""
    rows = []
    observed = {}

    def visit(node, a, b, chance, bets):
        if node.is_terminal():
            rows.append((a, b, chance, observed.setdefault(bets, len(observed))))
        elif node.is_chance_node():
            for action, prob in node.chance_outcomes():
                visit(node.child(action), a, b, chance*prob, bets)
        else:
            seat = node.current_player()
            info = node.information_state_string(seat)
            for action in node.legal_actions():
                index = ids[seat][seq.get_isa_key(info, action)]
                visit(node.child(action), index if seat == 0 else a, index if seat == 1 else b,
                      chance, bets + ((seat, action),))

    visit(game.game.new_initial_state(), 0, 0, 1., ())
    a, b, chance, key = map(np.asarray, zip(*rows))
    group = csr_matrix((chance, (key, np.arange(len(key)))))
    return a, b, group


def safe_actors(payoff, flow, opponents, floor):
    """Optimize a fresh realization plan for each target with a common security floor."""
    E, e = flow[0]
    F, f = flow[1]
    n = E.shape[1]
    eq = hstack([csr_matrix(E), csr_matrix((len(e), len(f)))], format='csr')
    upper = vstack([hstack([-payoff.T, csr_matrix(F.T)]),
                    csr_matrix(np.r_[np.zeros(n), -f])], format='csr')
    rhs = np.r_[np.zeros(F.shape[1]), -floor]
    plans = []
    for reward in (payoff @ opponents).T:
        result = linprog(np.r_[-reward, np.zeros(len(f))], A_eq=eq, b_eq=e, A_ub=upper,
                         b_ub=rhs, bounds=[(0, None)]*n + [(None, None)]*len(f),
                         options={'primal_feasibility_tolerance': 1e-9,
                                  'dual_feasibility_tolerance': 1e-9})
        if not result.success:
            raise ArithmeticError(result.message)
        plans.append(np.maximum(result.x[:n], 0))
    return np.column_stack(plans)


def audit(game, plan, ids, actions, b):
    """OpenSpiel best response to a behavioral strategy reconstructed from the plan."""
    policy = seq.sequence_to_policy([plan, b], game.game, ids, actions)
    table = {node.information_state_string(0): list(policy.action_probabilities(node, 0).items())
             for node in policy.states if node.current_player() == 0}
    br = pyspiel.TabularBestResponse(game.game, 1, table)
    return -br.value(game.game.new_initial_state().history_str()) / game.scale


def expand_risk_matrix(pool, payoff, flow, risk, worst):
    """Store a minimizing opponent for each row. Mixtures inherit the common floor."""
    F, f = flow[1]
    replies = []
    for plan in pool.T:
        result = linprog(payoff.T @ plan, A_eq=csr_matrix(F), b_eq=f,
                         options={'dual_feasibility_tolerance': 1e-9})
        if not result.success:
            raise ArithmeticError(result.message)
        replies.append(result.x)
    expanded = np.column_stack([risk, *replies])
    matrix = pool.T @ (payoff @ expanded)
    np.testing.assert_allclose(matrix.min(axis=1), worst, atol=1e-8, rtol=0)
    return expanded, matrix


def likelihoods(paths, own, opponents):
    a, b, group = paths
    probs = np.stack([group @ (plan[a, None] * opponents[b]) for plan in own.T])
    np.testing.assert_allclose(probs.sum(axis=1), 1., atol=1e-8, rtol=0)
    return probs


def simulate(likelihood, returns, test_probs, test_returns, seed, matches=128, hands=64):
    """The selector sees its own actor index and public bets from previous hands."""
    rng = np.random.default_rng(seed)
    trials = np.repeat(np.arange(test_returns.shape[1]), matches)
    belief = np.full((len(trials), returns.shape[1]), 1./returns.shape[1])
    cdf = np.cumsum(test_probs.transpose(0, 2, 1), axis=2)
    cdf[:, :, -1] = 1.
    choices = []
    scores = []
    for hand in range(hands):
        chosen = np.argmax(belief @ returns.T, axis=1) if hand else np.zeros(len(trials), int)
        scores.append(test_returns[chosen, trials])
        choices.append(chosen)
        events = np.sum(cdf[chosen, trials] < rng.random((len(trials), 1)), axis=1)
        belief *= likelihood[chosen, events]
        total = belief.sum(axis=1, keepdims=True)
        if np.any(total <= 0):
            raise ArithmeticError("Observed history has no training support")
        belief /= total
    return np.stack(scores).reshape(hands, -1, matches), np.stack(choices).reshape(hands, -1, matches)


def run_seed(seed, output, budgets):
    run = Path('outputs/leduc/dace')/str(seed)
    cfg = config(run/'config_resolved.yaml')
    state = require_final(run, cfg)
    game = Game(cfg['game'], cfg['game_params'])
    _, ids, actions, parents, raw, _ = seq.construct_vars(game.game)
    flow = seq.construct_constraint_vars(parents, ids, actions)
    payoff = csr_matrix(raw[0] / game.scale)
    paths = public_paths(game, ids)

    class BatchPolicy:
        def __init__(self, actor):
            self.actor = actor

        def batch_probs(self, obs, mask):
            return _batch_probs(self.actor, obs, mask)

    def plans(seat, actors):
        return actor_sequences(game, seat, actors, ids[seat], actions[seat], parents[seat], flow[seat])

    actors, rivals, _, matrix, _, value = load_population(run, state['version'])
    own = plans(0, actors)
    risk = plans(1, rivals)
    np.testing.assert_allclose(own.T @ (payoff @ risk), matrix, atol=1e-7, rtol=0)
    warm = json.loads((run/'checkpoints'/f"{cfg['warmstart_br_rounds']:04d}.json").read_text())
    anchors = {'warm': own[:, [state['P'].index(i) for i in warm['P']]] @ warm['x_ne'],
               'final': own @ state['x_ne']}
    # Uniform is already in the risk bank. Give training opponents equal prior mass.
    train = risk
    training_objectives = np.column_stack([train.mean(axis=1), train])
    rows = []
    for anchor_name, anchor in anchors.items():
        base = audit(game, anchor, ids, actions, risk[:, 0])
        for sigma in budgets:
            new = safe_actors(payoff, flow, training_objectives, base - sigma + 1e-7)
            pool = np.column_stack([anchor, new])
            worst = np.array([audit(game, p, ids, actions, risk[:, 0]) for p in pool.T])
            if min(worst) < base - sigma - 1e-9:
                raise ArithmeticError('Independent audit failed')
            expanded, matrix = expand_risk_matrix(pool, payoff, flow, risk, worst)
            scores = matrix[:, :train.shape[1]]
            likelihood = likelihoods(paths, pool, train)
            tag = f'{anchor_name}_{sigma:g}_{seed}'
            np.savez_compressed(output/f'{tag}.npz', plans=pool, worst=worst,
                                likelihood=likelihood, returns=scores, replies=expanded, M=matrix)
            print(tag, 'trained', len(worst)-1, 'base', base, flush=True)

            # Only the evaluator uses the held-out opponents below.
            other_seed = {11:22, 22:33, 33:11}[seed]
            _, other, _, _, _, _ = load_population(run.parent/str(other_seed))
            # Pair trained risk opponents with independently trained ones, omitting uniform.
            unseen = plans(1, other[1:])
            near = .9*risk[:, 1:] + .1*unseen
            cases, _, _ = opponent_suite(game)
            fixed = [c for c in cases if c.identity.startswith('fixed_')]
            tests = np.column_stack([near, plans(1, [BatchPolicy(c.first) for c in fixed])])
            names = [f'near_{i}' for i in range(1, risk.shape[1])] + [c.identity for c in fixed]
            equilibrium, _ = sequence_equilibrium(game.game)
            exact = seq.policy_to_sequence(game.game, equilibrium, ids)[0]
            nash_scores = exact @ (payoff @ tests)
            test_scores = pool.T @ (payoff @ tests)
            test_probs = likelihoods(paths, pool, tests)
            results, indices = simulate(likelihood, scores, test_probs, test_scores, seed)
            independent, new_indices = simulate(likelihood, scores, likelihoods(paths, pool, unseen),
                                                pool.T @ (payoff @ unseen), seed + 1000)
            indices = np.concatenate([indices, new_indices], axis=1)
            results = np.concatenate([results, independent], axis=1)
            names += [f'unseen_{i}' for i in range(1, risk.shape[1])]
            test_scores = np.column_stack([test_scores, pool.T @ (payoff @ unseen)])
            nash_scores = np.r_[nash_scores, exact @ (payoff @ unseen)]
            for j, name in enumerate(names):
                selected = indices[:, j]
                rows.append(dict(seed=seed, anchor=anchor_name, sigma=sigma, opponent=name,
                                 exact_nash=nash_scores[j], baseline=test_scores[0,j],
                                 gain=results[:,j].mean()-test_scores[0,j],
                                 static_gain=test_scores[1,j]-test_scores[0,j],
                                 history_gain=results[:,j].mean()-test_scores[1,j],
                                 baseline_risk=value-base, mean_risk=value-worst[selected].mean(),
                                 peak_delta=base-worst[selected].min(), bound=base-min(worst)))
    pd.DataFrame(rows).to_csv(output/f'seed{seed}.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=[11,22,33], required=True)
    parser.add_argument('--output', type=Path, default=Path('outputs/safe_actor_probe'))
    parser.add_argument('--sigma', nargs='+', type=float, default=[0., .005])
    args = parser.parse_args()
    if not all(np.isfinite(x) and x >= 0 for x in args.sigma):
        parser.error('A nonnegative finite sigma is required')
    args.output.mkdir(exist_ok=True, parents=True)
    run_seed(args.seed, args.output, args.sigma)
