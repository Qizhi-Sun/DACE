import itertools

import numpy as np
import pandas as pd
import pytest

from dace.crossplay import leduc_swap_seat, summarize_matches
from dace.engine import Game


def test_leduc_seat_mapping_preserves_observations_actions_and_reward_sign():
    original = Game("leduc_poker", {"starting_player": 0})
    mirrored = Game("leduc_poker", {"starting_player": 1})

    def compare(left, right):
        if left.is_terminal():
            assert right.is_terminal()
            assert left.returns() == right.returns()[::-1]
            return
        if not left.is_chance_node():
            role = left.current_player()
            assert right.current_player() == 1 - role
            obs, mask = original.inputs(left, role)
            mirror_obs, mirror_mask = mirrored.inputs(right, 1 - role)
            np.testing.assert_array_equal(obs, leduc_swap_seat(mirror_obs))
            np.testing.assert_array_equal(mask, mirror_mask)
        assert left.legal_actions() == right.legal_actions()
        for action in left.legal_actions():
            compare(left.child(action), right.child(action))

    for a, b in itertools.permutations(range(6), 2):
        left = original.game.new_initial_state().child(a).child(b)
        right = mirrored.game.new_initial_state().child(b).child(a)
        compare(left, right)


def test_win_requires_positive_total_and_roles_are_balanced_per_match():
    rows = pd.DataFrame([
        ("nash", "first", 0, .6), ("nash", "first", 1, .2), ("nash", "first", 2, -.4),
        ("nash", "second", 0, -.4), ("nash", "second", 1, -.2), ("nash", "second", 2, .0),
    ], columns=["opponent", "position", "match", "reward"])
    summary = summarize_matches(rows).set_index("position")
    assert summary.loc["balanced", "avg_hand_return"] == pytest.approx(-.2 / 6)
    assert summary.loc["balanced", ["win", "tie", "loss"]].tolist() == [1, 1, 1]
    assert summary.loc["first", ["win", "tie", "loss"]].tolist() == [2, 0, 1]
    with pytest.raises(ValueError, match="roles"):
        summarize_matches(rows.iloc[:-1])
