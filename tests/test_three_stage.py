import numpy as np
import pytest

from dace.engine import Game, uniform_policy
from dace.ppo import train_relative_rival
from experiments.joint import Pool, target_group, row_weights, challenge_weights, STAGES
from experiments.leduc import LeducSampler
from experiments.three_stage import corrected


def test_three_stage_arms_and_allocation():
    assert [len(arms) for arms in STAGES.values()] == [5, 4, 4]
    assert set(STAGES["joint"].values()) == {
        (row, col) for row in ("single", "multi") for col in ("single", "hybrid")
    }
    mu = np.array([[3.0, 2.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 3.0], [1.0, 0.5, 0.0]])
    group = target_group(mu, 0)
    np.testing.assert_allclose(group, [0.5, 0.25, 0, 0.25])
    for uniform in [True, False]:
        w = row_weights(mu, group, uniform, True)
        assert w[4] == 0
        np.testing.assert_allclose(w[:4], group * 0.5)
        np.testing.assert_allclose(w[5:], [0.25, 0.25] if uniform else [0.5, 0])
    assert row_weights(np.zeros_like(mu), group, False, False).sum() == pytest.approx(1.0)


def test_shared_excess_and_fallback():
    v = challenge_weights(np.array([0.07, 0.04, 0.01]))
    assert v[0] > v[1] > v[2] > 0 and v.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(challenge_weights(np.zeros(4)), [0.25] * 4)
    M = np.array([[0.1, 0.4], [0.1, 0.3]])
    S = Pool([], [], [], M, np.array([[0.0], [1.0]]), np.array([1.0, 0.0]), np.ones_like(M))
    # A positive budget still permits a small non-reference probability.
    share = 0.025 / (0.1 + 1.96 * np.sqrt(2))
    np.testing.assert_allclose(corrected(S), [[1 - share, share]])
    S.p = np.array([0.5, 0.5])
    S.R[:] = 1.0
    # Neither uncertain row is feasible alone; the explicit anchor is feasible.
    x = corrected(S)[0]
    assert x.sum() == pytest.approx(1.0) and x.min() > 0.48


def test_second_seat_training_continues_optimizer():
    game = Game("leduc_poker")
    sampler = LeducSampler(game)
    actors = [uniform_policy(game, "first"), uniform_policy(game, "second")]
    state = {}
    for j in [1, 2]:
        _, stats = train_relative_rival(
            game,
            actors,
            np.array([1.0, 0]),
            np.array([0.0, 1.0]),
            128,
            j,
            {"device": "cpu", "ppo": {"epochs": 1, "minibatch": 128}},
            "rival",
            rollout_factory=sampler.rollout_factory(),
            continuation=state,
        )
        assert stats["actual_steps"] == 128
        assert all(int(v["step"]) == j for v in state["optimizer"]["state"].values())
