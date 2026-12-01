import numpy as np
import pytest

from dace.engine import Game, rule_policy, uniform_policy
from dace.static_audit import static_sampled


@pytest.mark.parametrize("name,params", [
    ("markov_soccer", {"horizon": 4}),
    ("oshi_zumo", {"horizon": 4, "coins": 3, "size": 1}),
])
def test_static_audit_estimates_from_heldout_episodes_and_resumes(name, params, tmp_path, monkeypatch):
    game = Game(name, params)
    P = [uniform_policy(game, "p0"), rule_policy(game, "p1", 153)]
    Q = [uniform_policy(game, "q0"), rule_policy(game, "q1", 372)]
    M = np.array([[.25, -.25], [-.25, .25]])
    cfg = dict(device="cpu", ppo={"num_envs": 4, "rollout": 8, "epochs": 1, "minibatch": 4},
               audit_steps=11, audit_eval_episodes=9, audit_seeds=2)
    ref = -.3
    result = static_sampled(game, P, Q, M, ref, cfg, 11, tmp_path, 3)
    assert result["static_training_steps"] == 44 and result["static_heldout_episodes"] == 27
    assert result["static_selection_episodes"] == 36
    with np.load(tmp_path/result["static_heldout_path"], allow_pickle=False) as data:
        a, b, profile = (data[k].mean() for k in ("response_a", "response_b", "profile"))
        assert all(len(data[k]) == 9 for k in ("response_a", "response_b", "profile"))
        assert len(set(np.concatenate([data[k+"_seeds"] for k in ("response_a","response_b","profile")]))) == 27
    assert result["sampled_nash_conv_lower_estimate"] == pytest.approx(a-b)
    assert result["reference_relative_shortfall_estimate"] == pytest.approx(ref-b)
    assert result["a_deviation_gain"] == pytest.approx(a-profile)
    assert result["b_deviation_gain"] == pytest.approx(profile-b)
    monkeypatch.setattr("dace.static_audit.train_br", lambda *args, **kwargs: pytest.fail("retrained responses"))
    assert result == static_sampled(game, P, Q, M, ref, cfg, 11, tmp_path, 3)
