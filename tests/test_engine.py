import numpy as np
import pytest

from dace.engine import Game, load_policy, payoff, play, rule_policy, save_policy, uniform_policy
from dace.ppo import train_br, train_selfplay


def test_kuhn_private_card_observation_and_episode_result():
    game = Game("kuhn_poker")
    state = game.game.new_initial_state().child(0)
    obs1, mask1 = game.inputs(state.child(1), 0)
    obs2, mask2 = game.inputs(state.child(2), 0)
    np.testing.assert_array_equal(obs1, obs2)
    np.testing.assert_array_equal(mask1, mask2)
    pi = uniform_policy(game, "uniform")
    traj, r = play(game, pi, pi, 1)
    assert traj.shape[1] == game.feature_dim and traj.dtype == np.float32
    assert traj[-1, -1] == 1 and np.all(traj[:-1, -1] == 0)
    assert r in {-1, -.5, .5, 1}
    np.testing.assert_allclose(payoff(game, pi, pi, 3, 2, True)[0], 1/16)


def test_simultaneous_soccer_masks_and_hidden_joint_action():
    game = Game("markov_soccer", {"horizon": 5})
    pi = rule_policy(game, "movement", 14)
    trajectory, r = play(game, pi, pi, 42)
    assert trajectory.shape[1] == game.feature_dim
    assert np.all(trajectory[:, game.obs_dim + game.n_actions:game.obs_dim + 2*game.n_actions] == 0)
    assert abs(r) <= 1


def test_legal_action_checkpoint_and_sampled_payoffs(tmp_path):
    game = Game("leduc_poker")
    state = game.game.new_initial_state().child(0).child(1)
    obs, mask = game.inputs(state, 0)
    for policy in (uniform_policy(game, "u"), rule_policy(game, "r", 9)):
        p = policy.probs(obs, mask)
        assert p.sum() == pytest.approx(1) and np.all(p[~mask] == 0)
        save_policy(policy, tmp_path / "frozen.pt")
        recovered = load_policy(tmp_path / "frozen.pt")
        np.testing.assert_equal(recovered.probs(obs, mask), p)
        assert recovered.policy_id == policy.policy_id
        assert payoff(game, policy, recovered, 2, 9)[2] == 9


def test_ppo_exact_decision_budget_and_episode_opponent_sampling(tmp_path):
    game = Game("kuhn_poker")
    pi = uniform_policy(game, "u")
    rival = rule_policy(game, "r", 11)
    cfg = {"device": "cpu", "ppo": {"num_envs": 8, "rollout": 128, "minibatch": 64, "epochs": 1}}
    trained, stats = train_br(game, [pi, rival], [.25, .75], 1, 517, 18, cfg, "br", own_population=[pi, rival])
    assert stats["actual_steps"] == 517 and stats["env_steps"] >= 517
    assert sum(stats["opponent_counts"]) >= stats["episodes"] > 220
    assert .18 < stats["opponent_counts"][0] / sum(stats["opponent_counts"]) < .32
    assert stats["psd_mean_kl"] > 0
    save_policy(trained, tmp_path / "br.pt")
    recovered = load_policy(tmp_path / "br.pt")
    obs, mask = game.inputs(game.game.new_initial_state().child(0).child(1), 0)
    np.testing.assert_equal(trained.probs(obs, mask), recovered.probs(obs, mask))
    selfplay, info = train_selfplay(game, 33, 19, cfg, "sp")
    assert info["actual_steps"] == 33 and selfplay.policy_id == "sp"


def test_sampler_preserves_zero_probability_on_float32_roundoff():
    from dace.engine import categorical
    class HighUniform:
        def random(self):
            return 1 - 1.e-10
    assert categorical(np.array([.7, .29999995, 0.], dtype=np.float32), HighUniform()) == 1


def test_psd_sequence_mixture_conditions_on_own_prefix_reach():
    from types import SimpleNamespace
    from dace.ppo import _psd
    class TwoStates:
        def __init__(self, rows):
            self.rows = np.array(rows)
        def batch_probs(self, obs, mask):
            return self.rows
    members = [TwoStates([[.9,.1],[1.,0.]]), TwoStates([[.1,.9],[0.,1.]])]
    batch = SimpleNamespace(episodes=[SimpleNamespace(indices=[0,1])], actions=[0,0])
    obs, mask = np.zeros((2,1)), np.ones((2,2), bool)
    current = np.array([[.5,.5],[.9,.1]])
    log_q, _, _, distance = _psd(batch, members, [[.5,.5]], current, obs, mask)
    np.testing.assert_allclose(np.exp(log_q), current)
    assert distance == pytest.approx(0., abs=1e-12)


def test_psd_leduc_neural_policy_matches_its_checkpoint_payoff():
    game = Game("leduc_poker")
    pi = uniform_policy(game, "u")
    cfg = {"device": "cpu", "ppo": {"num_envs": 4, "rollout": 40, "minibatch": 20, "epochs": 1}}
    br, stats = train_br(game, [pi], [1], 0, 80, 33, cfg, "br", own_population=[pi])
    mean, var, count = payoff(game, br, pi, 1, 1, True)
    assert count > 100 and -1 < mean < 1 and 0 < var < 1
    assert stats["psd_mean_kl"] > 0


@pytest.mark.parametrize("input_params, horizon", [({}, 40), ({"horizon": 12}, 12)])
def test_missing_soccer_uses_explicit_oshi_configuration(monkeypatch, input_params, horizon):
    import pyspiel
    registered = list(pyspiel.registered_names())
    monkeypatch.setattr(pyspiel, "registered_names", lambda: [n for n in registered if n != "markov_soccer"])
    g = Game("markov_soccer", input_params)
    assert g.requested_name == "markov_soccer" and g.name == "oshi_zumo"
    assert g.params == {"coins": 5, "size": 2, "min_bid": 1, "horizon": horizon}
    u = uniform_policy(g, "u")
    trajectory, r = play(g, u, u, 88)
    assert len(trajectory) <= horizon and abs(r) <= 1


def test_rollout_bootstraps_only_truncated_episode_and_times_work():
    from types import SimpleNamespace
    from dace.ppo import Batch, _advantages
    batch = Batch(actions=[0, 0], values=[.2, -.5], rewards=[0., -1.],
                  episodes=[SimpleNamespace(indices=[0], bootstrap=.75),
                            SimpleNamespace(indices=[1], bootstrap=0.)])
    np.testing.assert_allclose(_advantages(batch, .9, .95), [.475, -.5])
    g = Game("markov_soccer", {"horizon":40})
    _, info = train_br(g, [uniform_policy(g, "u")], [1.], 0, 1, 91, {"device":"cpu"}, "small")
    assert info["truncated_episodes"] == 1
    assert 0 < info["rollout_seconds"] < info["elapsed_seconds"]
    assert 0 < info["optimization_seconds"] < info["elapsed_seconds"]
    assert info["rollout_seconds"] + info["optimization_seconds"] <= info["elapsed_seconds"]
