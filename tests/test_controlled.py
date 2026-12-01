import numpy as np
import pandas as pd
import pytest

from dace.controlled import opponent_suite, switch_effects
from dace.engine import Game


@pytest.mark.parametrize('name', ['kuhn_poker', 'leduc_poker'])
def test_controlled_bank_has_verified_equilibrium_and_crossing_pair(name):
    game = Game(name)
    tests, fixed_policies, details = opponent_suite(game)
    assert details['nash_conv'] < 1e-8
    if name == 'kuhn_poker':
        assert details['game_value'] == pytest.approx(-1/36)
    assert len(fixed_policies) == 5
    assert min(details['wrong_response_loss'].values()) >= .03
    assert np.min(details['calibration_risk_payoffs']) >= details['calibration_floor'] - 1e-7
    assert {details['A'], details['B']} == {'raise_often', 'fold_often'}
    cases = {case.identity: case for case in tests}
    for start, end in [('A','B'),('B','A')]:
        case = cases[f'{start}_to_{end}']
        state = case.start(3)
        for _ in range(16):
            assert state.policy is cases[f'fixed_{start}'].first
            state.update(None, 0.)
        assert state.policy is cases[f'fixed_{end}'].first
        assert cases[f'fixed_{start}'].start(3).policy is case.first


def test_switch_effect_uses_destination_control_and_separates_switch_hand():
    rows = []
    for matchup, rewards in [('A_to_B', [-2., -1., 0., 1., 2., 3., 4., 5.]),
                             ('fixed_B', [2.]*8), ('fixed_A', [9.]*8)]:
        rows.extend(dict(opponent=matchup, episode=i+17, reward=r, match=0,
                         mode='lp', horizon=32, epsilon=.025)
                    for i,r in enumerate(rewards))
    frame = switch_effects(pd.DataFrame(rows))
    delta = frame[frame.direction.eq('A_to_B')].set_index('window').delta
    assert delta['switch_hand'] == -4.
    assert delta['first_4'] == -2.5
    assert delta['next_4'] == 1.5
