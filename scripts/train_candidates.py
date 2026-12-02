"""Generate safe response mixtures offline from training tasks and audit them in the full poker game."""
import argparse
from pathlib import Path

import numpy as np
import pyspiel
from open_spiel.python import policy
from open_spiel.python.algorithms import policy_aggregator, sequence_form_utils
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

from dace.engine import Game
from dace.experiment import config, json_file, require_final
from dace.lp import nash
from dace.offline_candidates import file_hash
from dace.population import load_population


class ActorPolicy(policy.Policy):
    def __init__(self, game, actor):
        super().__init__(game.game, [0])
        self.game_info = game
        self.actor = actor
        self.cached = {}

    def action_probabilities(self, state, player_id=None):
        key = state.information_state_string(0)
        if key not in self.cached:
            probs = self.actor.probs(*self.game_info.inputs(state, 0))
            self.cached[key] = {action: float(probs[action]) for action in state.legal_actions(0)}
        return self.cached[key]


def audited_worst(game, wrapped, weights):
    active = np.flatnonzero(weights)
    aggregate = policy_aggregator.PolicyAggregator(game.game).aggregate(
        [0], [[wrapped[i] for i in active], []], [weights[active], []])
    table = {key: list(row.items()) for key, row in aggregate.policy[0].items()}
    response = pyspiel.TabularBestResponse(game.game, 1, table)
    return -response.value(game.game.new_initial_state().history_str())/game.scale


def actor_sequences(game, role, actors, ids, actions, parents, flow):
    inputs = {}

    def visit(state):
        if state.is_terminal():
            return
        if state.current_player() == role:
            key = state.information_state_string(role)
            if key not in inputs:
                inputs[key] = game.inputs(state, role)
        for action in state.legal_actions():
            visit(state.child(action))

    visit(game.game.new_initial_state())
    observations, masks = map(np.stack, zip(*inputs.values()))
    probs = np.stack([actor.batch_probs(observations, masks) for actor in actors], axis=-1)
    plans = np.full((len(ids), len(actors)), np.nan)
    plans[0] = 1.
    for key, probabilities in zip(inputs, probs):
        prior = plans[ids[parents[key]]]
        for sequence in actions[key]:
            action = sequence_form_utils.get_action_from_key(sequence)
            plans[ids[sequence]] = prior*probabilities[action]
    A, b = flow
    if not np.allclose(A @ plans, b[:, None], atol=1e-7, rtol=0):
        raise ArithmeticError('Invalid actor realization plans')
    return plans


def sequence_payoffs(game, own, rivals, matrix):
    _, ids, actions, parents, payoffs, _ = sequence_form_utils.construct_vars(game.game)
    flow = sequence_form_utils.construct_constraint_vars(parents, ids, actions)
    P, Q = [actor_sequences(game, i, pool, ids[i], actions[i], parents[i], flow[i])
            for i, pool in enumerate((own, rivals))]
    G = payoffs[0].T @ P / game.scale
    if not np.allclose(G.T @ Q, matrix, atol=1e-7, rtol=0):
        raise ArithmeticError('Sequence-form payoffs disagree with frozen pool')
    return G, flow[1]


def fit_candidates(game, actors, gains, flow, matrix, rewards, reference, epsilon, extra, targets, wrappers):
    x_nash, _, restricted_value = nash(matrix)
    baseline = audited_worst(game, wrappers, x_nash)
    requested_floor = baseline-extra
    pool_floor = min(reference, restricted_value)-epsilon
    F, f = flow
    n, m = len(actors), len(f)
    over_sequences = hstack([-csr_matrix(gains), csr_matrix(F.T)])
    inequalities = vstack([over_sequences, csr_matrix(np.r_[np.zeros(n), -f]),
                           hstack([-csr_matrix(matrix.T), csr_matrix((matrix.shape[1], m))])])
    # f @ u lower-bounds the payoff against every opponent realization plan if F.T @ u <= G @ x.
    rhs = np.r_[np.zeros(gains.shape[0]), -requested_floor, np.full(matrix.shape[1], -pool_floor)]
    interior_rhs = rhs.copy()
    interior_rhs[gains.shape[0]] -= 1e-8
    equalities = [np.r_[np.ones(n), np.zeros(m)]]
    bounds = [(0, None)]*n + [(None, None)]*m
    options = {'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9}
    objectives = [(target.policy_id, reward) for target, reward in zip(targets, rewards.T)]
    objectives.append(('mean_training_target', rewards.mean(axis=1)))
    weights = [x_nash]
    worst = [baseline]
    ids = ['pool_nash']
    rejected = []
    for name, reward in objectives:
        for limits in (interior_rhs, rhs):
            solved = linprog(np.r_[-reward, np.zeros(m)], A_ub=inequalities, b_ub=limits,
                             A_eq=equalities, b_eq=[1.], bounds=bounds, method='highs', options=options)
            if solved.status != 2:
                break
        if not solved.success:
            raise ArithmeticError(solved.message)
        x = np.maximum(solved.x[:n], 0.)
        x /= x.sum()
        exact = audited_worst(game, wrappers, x)
        if exact < requested_floor or min(x @ matrix) < pool_floor-1e-8:
            rejected.append(name)
            continue
        weights.append(x)
        worst.append(exact)
        ids.append(name)
    return dict(weights=np.stack(weights).tolist(), worst_returns=worst, baseline_worst=baseline,
                extra=extra, target_ids=ids, rejected=rejected, pool_floor=pool_floor,
                pool_epsilon=epsilon, game_value=reference)


def train(run, output, budgets, epsilon):
    cfg_path = run/'config_resolved.yaml'
    cfg = config(cfg_path)
    if cfg['game'] not in ('leduc_poker', 'kuhn_poker') or cfg['method'] != 'dace':
        raise ValueError('Offline poker response libraries require a completed DACE poker run')
    if not all(np.isfinite(x) and x >= 0 for x in (*budgets, epsilon)):
        raise ValueError('Use finite nonnegative risk budgets')
    snapshot = require_final(run, cfg)
    version = snapshot['version']
    P, Q, targets, matrix, rewards, reference = load_population(run, version)
    game = Game(cfg['game'], cfg['game_params'])
    gains, flow = sequence_payoffs(game, P, Q, matrix)
    wrappers = [ActorPolicy(game, actor) for actor in P]
    manifest = dict(format_version=1, seed=cfg['seed'], game=cfg['game'], version=version,
                    actor_ids=[p.policy_id for p in P], actor_hashes=[snapshot['registry'][p.policy_id]['sha256'] for p in P],
                    training_target_ids=[p.policy_id for p in targets], checkpoint_sha256=file_hash(run/'checkpoints'/f'{version:04d}.json'),
                    matrices_sha256=file_hash(run/snapshot['matrices']), config_sha256=file_hash(cfg_path),
                    context_sha256=file_hash(run/'context.pt'))
    for extra in budgets:
        result = fit_candidates(game, P, gains, flow, matrix, rewards, reference, epsilon, extra, targets, wrappers)
        path = output/f"seed{cfg['seed']}_extra{extra:g}.json"
        json_file(path, {**manifest, **result})
        print(f"{path}: {len(result['weights'])} mixtures, max risk increase "
              f"{result['baseline_worst'] - min(result['worst_returns']):.10f}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--extra', nargs='+', type=float, default=[0., .005])
    p.add_argument('--epsilon', type=float, default=.025)
    args = p.parse_args()
    train(args.run, args.output, args.extra, args.epsilon)
