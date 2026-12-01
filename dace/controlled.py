"""Controlled poker tests calibrated without the evaluated agents."""
from itertools import combinations

import numpy as np
import pandas as pd
from open_spiel.python import policy as spiel_policy
from open_spiel.python.algorithms import best_response, exploitability

from dace.banks import TabularPolicy
from dace.lp import frontier, sequence_equilibrium
from dace.opponents import fixed, switching


SWITCH_EPISODE = 17
MIN_GAP = .03
CALIBRATION_EPSILON = .025
STYLES = ('raise_often', 'call_often', 'fold_often', 'uniform')


class BettingRule(spiel_policy.Policy):
    """Fixed action preferences using only the player's legal information."""

    def __init__(self, game, style):
        super().__init__(game.game, [1])
        self.style = style
        self.name = game.name

    def action_probabilities(self, state, player_id=None):
        role = state.current_player() if player_id is None else player_id
        legal = state.legal_actions(role)
        if self.style == 'uniform':
            return {a: 1. / len(legal) for a in legal}
        if self.name == 'kuhn_poker':
            facing_bet = state.information_state_string(role).endswith('b')
            favorite = int(self.style == 'raise_often' or
                           (self.style == 'call_often' and facing_bet))
        else:
            favorite = {'raise_often': 2, 'call_often': 1, 'fold_often': 0}[self.style]
            if favorite not in legal:
                favorite = 1  # Check/call when the priority action is unavailable.
        return {a: .05 / len(legal) + .95 * (a == favorite) for a in legal}


def frozen_seat(game, policy, seat, name):
    """Copy behavioral probabilities into the local observation policy interface."""
    table = {}

    def visit(node):
        if node.is_terminal():
            return
        if node.current_player() == seat:
            obs, legal = game.inputs(node, seat)
            actions = policy.action_probabilities(node, seat)
            probs = np.array([actions.get(i, 0.) for i in range(game.n_actions)])
            if np.any(probs[~legal]) or np.min(probs) < -1e-10 or not np.isclose(probs.sum(), 1.):
                raise ArithmeticError(f'invalid probabilities for {name}')
            key = obs.tobytes()
            if key in table and not np.allclose(table[key], probs):
                raise ArithmeticError(f'inconsistent policy for one information state: {name}')
            table[key] = probs
        for action in node.legal_actions():
            visit(node.child(action))

    visit(game.game.new_initial_state())
    return TabularPolicy(name, table)


def opponent_suite(game):
    """Build stationary and switching opponents and record exact calibration values."""
    if game.name not in {'kuhn_poker', 'leduc_poker'}:
        raise ValueError('The controlled equilibrium suite currently supports OpenSpiel Kuhn and Leduc poker.')
    profile, value = sequence_equilibrium(game.game)
    conv = float(exploitability.nash_conv(game.game, profile) / game.scale)
    if abs(conv) > 1e-8:
        raise ArithmeticError(f'equilibrium policy failed the full-game audit: NashConv {conv:g}')
    nash_opponent = frozen_seat(game, profile, 1, 'controlled_nash')
    rules = [BettingRule(game, style) for style in STYLES]
    policies = [frozen_seat(game, rule, 1, f'controlled_{style}') for rule, style in zip(rules, STYLES)]
    # Build an independent response pool with exact best replies and a Nash safety option.
    responses = [frozen_seat(game, best_response.BestResponsePolicy(game.game, 0, rule),
                             0, f'calibration_{style}') for rule, style in zip(rules, STYLES)]
    responses.append(frozen_seat(game, profile, 0, 'calibration_nash'))
    cross = np.array([[game.exact_tree.evaluate(a, b)[0] for b in policies] for a in responses])
    risk = np.array([[game.exact_tree.evaluate(a, nash_opponent)[0]] for a in responses])
    normalized_value = value / game.scale
    floor = normalized_value - CALIBRATION_EPSILON
    responses_at_floor = np.stack([frontier(risk, target, floor)[0] for target in cross.T])
    calibrated = responses_at_floor @ cross

    def gaps(pair):
        a, b = pair
        return (float(calibrated[a, a] - calibrated[b, a]), float(calibrated[b, b] - calibrated[a, b]))

    # Prefer the most contrasting action tendencies when independently certified by the payoff test.
    opposite = (0, 2)
    eligible = [pair for pair in combinations(range(len(rules)), 2) if min(gaps(pair)) >= MIN_GAP]
    if not eligible:
        raise ValueError(f'No fixed pair reaches both calibration gaps of {MIN_GAP:g} in {game.name}.')
    a, b = opposite if opposite in eligible else max(eligible, key=lambda pair: min(gaps(pair)))
    pa, pb = policies[a], policies[b]
    a_loss, b_loss = gaps((a, b))
    fixed_tests = [fixed(p, 'fixed_A' if i == a else 'fixed_B' if i == b else f'fixed_{STYLES[i]}',
                         'controlled_betting_rules', 'controlled_fixed')
                   for i, p in enumerate(policies)]
    tests = [fixed(nash_opponent, 'exact_nash', 'controlled_sequence_form', 'controlled_nash'),
             *fixed_tests,
             switching(pa, pb, 'A_to_B', 'controlled_betting_rules', 'fixed_switch'),
             switching(pb, pa, 'B_to_A', 'controlled_betting_rules', 'fixed_switch')]
    details = dict(game=game.name, game_value=normalized_value, nash_conv=conv,
                   A=STYLES[a], B=STYLES[b], switch_episode=SWITCH_EPISODE,
                   calibration_styles=list(STYLES), calibration_matrix=calibrated.tolist(),
                   calibration_epsilon=CALIBRATION_EPSILON, calibration_floor=floor,
                   calibration_risk_payoffs=(responses_at_floor @ risk).ravel().tolist(),
                   calibration_minimum_gap=MIN_GAP,
                   wrong_response_loss=dict(against_A=a_loss, against_B=b_loss))
    return tests, [nash_opponent, *policies], details


def switch_effects(frame):
    """Compare each switch with the fixed destination at the same match and hand."""
    keys = ['mode', 'epsilon', 'horizon', 'match', 'episode']
    rows = []
    windows = {'switch_hand': (0, 0), 'first_4': (0, 3), 'next_4': (4, 7)}
    for direction, reference in [('A_to_B', 'fixed_B'), ('B_to_A', 'fixed_A')]:
        switched = frame.loc[frame.opponent.eq(direction), keys + ['reward']]
        control = frame.loc[frame.opponent.eq(reference), keys + ['reward']]
        paired = switched.merge(control, on=keys, suffixes=('_switch', '_control'), validate='one_to_one')
        if len(paired) != len(switched):
            raise ValueError(f'Missing fixed-destination control for {direction}')
        for window, (lo, hi) in windows.items():
            part = paired[paired.episode.between(SWITCH_EPISODE + lo, SWITCH_EPISODE + hi)]
            part = part.assign(delta=part.reward_switch - part.reward_control)
            for (mode, epsilon, horizon), group in part.groupby(keys[:3]):
                rows.append(dict(direction=direction, destination=reference, window=window,
                                 mode=mode, epsilon=epsilon, horizon=horizon,
                                 switched_return=group.reward_switch.mean(),
                                 control_return=group.reward_control.mean(), delta=group.delta.mean(),
                                 matches=group.match.nunique(), hands=len(group)))
    return pd.DataFrame(rows)
