import numpy as np
import pytest
import torch

from dace.context import Predictor
from dace.engine import Game, uniform_policy
from dace.lp import solve_batch, solve_frontier
from dace.ppo import ActorCritic
from experiments.ablation import FIXED_ARMS, distribution, plan, training_weights
from experiments.fixed_share import target_order, paired_differences
from experiments.history import MatchSampler, advance
from experiments.leduc import LeducSampler


def test_dual_controls_and_zero_weights():
    mu = np.array([0.0, 2.0, 1.0, 0.0])
    for arm, expected in [
        ("dual", [1, 0, 2, 1, 0]),
        ("fixed", [3, 0, 2, 1, 0]),
        ("uniform", [1, 0.75, 0.75, 0.75, 0.75]),
        ("target", [1, 0, 0, 0, 0]),
    ]:
        np.testing.assert_allclose(distribution(arm, mu, 11), np.asarray(expected) / sum(expected))
    shuffled = distribution("shuffle", mu, 11)
    assert shuffled[0] == 0.25
    np.testing.assert_allclose(np.sort(shuffled[1:]), np.sort(mu / 4))
    assert distribution("dual", np.zeros(3), 0)[0] == 1.0
    assert distribution("fixed", np.zeros(3), 0)[0] == 0.5
    assert sorted(plan(11)) == list(range(17)) and plan(11) != plan(22)


def test_warm_lp_matches_individual_solver():
    rng = np.random.default_rng(7)
    M = rng.normal(size=(20, 34))
    p = rng.dirichlet(np.ones(20))
    D = (p @ M - M).T
    objectives = rng.normal(size=(12, 20))
    # Initialize the global scheduler with ordinary SciPy settings first.
    solve_frontier(M, objectives[0], p @ M - 0.025)
    for c, x in zip(objectives, solve_batch(D, 0.025, objectives)):
        expected = solve_frontier(M, c, p @ M - 0.025)
        assert x @ c == pytest.approx(expected.value, abs=1e-7)
        assert (D @ x).max() <= 0.0250001


def test_fixed_share_exclusion_and_permutation():
    mu = np.array([100.0, 0.0, 1.0, 3.0, 0.0])
    a, b, c = [training_weights(arm, mu, 17, [0]) for arm in FIXED_ARMS]
    np.testing.assert_allclose(a, [0.5, 0, 0, 0.125, 0.375, 0])
    np.testing.assert_allclose(b, [0.5, 0, 0.125, 0.125, 0.125, 0.125])
    np.testing.assert_allclose(c[:2], [0.5, 0])
    np.testing.assert_allclose(sorted(c[2:]), sorted(a[2:]))
    assert not np.array_equal(a, c)
    for arm in FIXED_ARMS:
        np.testing.assert_allclose(training_weights(arm, [2, 0, 0], 17, [0]), [0.5, 0, 0.25, 0.25])
        np.testing.assert_allclose(training_weights(arm, mu, 17), training_weights(arm, 3 * mu, 17))
    order = target_order(1, 6)
    assert len(order) == 102 and order != target_order(2, 6)
    for i in range(0, 102, 17):
        assert sorted(order[i : i + 17]) == list(range(17))


def test_fixed_share_compares_paired_runs():
    import pandas as pd

    frame = pd.DataFrame(
        [
            dict(seed=s, trial=t, arm=m, gain=s + t + i, mean_risk=i, peak=i, over_rate=0)
            for s in (11, 22)
            for t in range(5)
            for i, m in enumerate(FIXED_ARMS)
        ]
    )
    out = paired_differences(frame).query("metric=='gain'")
    assert out.pairs.tolist() == [10, 10]
    for key in ("low", "delta", "high"):
        assert out[key].tolist() == [-1, -2]


@pytest.mark.parametrize("seat", [0, 1])
def test_sampled_ppo_replays_legal_both_seats_decisions(seat):
    torch.set_num_threads(1)
    game = Game("leduc_poker")
    sampler = LeducSampler(game)
    rival = uniform_policy(game, "r")
    net = ActorCritic(game)
    rollout = sampler.rollout_factory()(
        game, net, "cpu", [rival], np.ones(1), seat, [np.random.default_rng(i) for i in range(4)]
    )
    for n in (1, 99, 2048):
        batch = rollout.collect(n, 64, True)
        assert len(batch.actions) == n
        for ep in batch.episodes:
            replay = game.game.new_initial_state()
            it = iter(ep.indices)
            for a in ep.state.history():
                if replay.current_player() == seat:
                    j = next(it)
                    obs, mask = game.inputs(replay, seat)
                    np.testing.assert_array_equal(batch.obs[j], obs)
                    assert mask[a] and a == batch.actions[j]
                replay.apply_action(a)
            assert next(it, None) is None
            if replay.is_terminal():
                assert batch.rewards[ep.indices[-1]] == replay.returns()[seat] / game.scale
            else:
                assert ep is batch.episodes[-1] and replay.current_player() == seat
                assert batch.rewards[-1] == 0.0


def test_batched_gru_matches_single_hand_update():
    torch.set_num_threads(1)
    game = Game("leduc_poker")
    sim = MatchSampler(game)
    player = uniform_policy(game, "a")
    rival = uniform_policy(game, "b")
    m = Predictor(game.feature_dim, 1, 8, 4)
    idx = np.zeros(32, dtype=int)
    z = m.initial(len(idx))
    for i in range(3):
        e, last, r = sim.play(([player], [rival]), (idx, idx), np.random.default_rng(i))
        assert np.all(e[np.arange(len(r)), last, -1] == 1)
        np.testing.assert_allclose(e[np.arange(len(r)), last, -2], r, atol=1e-7)
        expected = torch.cat(
            [m.advance(z[j : j + 1], e[j, : t + 1], 0, r[j]) for j, t in enumerate(last)]
        )
        (z,) = advance([m], [z], e, last, idx, r)
        torch.testing.assert_close(z, expected, atol=1e-6, rtol=1e-5)
