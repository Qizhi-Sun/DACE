import numpy as np
import pytest

from dace.ppo import Episode, conditional_weights
from dace.risk import audit_bank, boundary, confirm


class Coin:
    def __init__(self, p):
        self.p = p

    def batch_probs(self, obs, mask):
        return np.tile([self.p, 1 - self.p], (len(obs), 1))


def test_condition_on_full_hand_and_avoid_underflow():
    actors = [Coin(.6), Coin(.4), Coin(.99)]
    episodes = [Episode(None, 1, 0) for _ in range(4)]
    for ep, actions in zip(episodes, [[0], [0, 1], [0] * 3000, []]):
        ep.opponent_trace = [([0], [1, 1], a) for a in actions]
    actual = conditional_weights(episodes, actors, [1,0,0], [0,1,0])
    np.testing.assert_allclose(actual, [.2,0,1,0], atol=1e-12)
    np.testing.assert_allclose(conditional_weights(episodes, actors, [.5,.5,0], [.5,.5,0]), 0)
    with pytest.raises(ValueError):
        conditional_weights(episodes, [Coin(0)], [1], [1])


def test_probe_separates_old_feasible_set_and_fresh_data():
    class Draws:
        def draw(self, actors, weights, rival, seed, count):
            return np.full(count, np.array(weights) @ actors)

    actors, anchor = [0., -.3], np.array([1., 0.])
    M = np.zeros((2, 1))
    x = boundary(M, anchor, .025, actors)
    np.testing.assert_allclose(x, [0, 1])
    evidence = confirm(Draws(), actors, None, anchor, dict(original=anchor, search=x),
                       2, 10000, .025, .05)
    assert evidence['original']['status'] == 'below'
    assert evidence['search']['status'] == 'violation'
    report, = audit_bank(Draws(), actors, [type('Rival', (), {'policy_id':'b'})()],
                         M, anchor, .025, 10, 10000)
    assert report['status'] == 'violation'
    assert report['estimate'] == pytest.approx(.3)
    updated = boundary(np.c_[M, actors], anchor, .025, actors)
    assert (anchor-updated) @ actors == pytest.approx(.025)
