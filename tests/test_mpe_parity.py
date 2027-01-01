"""Check every cycle against MPE2, including player-local observations and original rewards."""

import numpy as np
import pytest
from experiments.generalization.world import World
from experiments.generalization.particles import Particles
from experiments.generalization.run import protocol

mpe2 = pytest.importorskip("mpe2")
from mpe2 import simple_push_v3, simple_adversary_v3, simple_tag_v4  # noqa: E402


@pytest.mark.parametrize(
    ("name", "module", "args"),
    [
        ("push", simple_push_v3, {}),
        ("adversary", simple_adversary_v3, {"N": 2}),
        (
            "tag",
            simple_tag_v4,
            {"num_good": 1, "num_adversaries": 1, "num_obstacles": 2},
        ),
    ],
)
def test_physics(name, module, args):
    env = module.parallel_env(max_cycles=25, continuous_actions=False, **args)
    for seed in range(24):
        obs, _ = env.reset(seed=seed)
        w = World(name, 1, np.random.default_rng(seed))
        rng = np.random.default_rng(9000 + seed)
        for step in range(25):
            a, b = w.observe()
            np.testing.assert_allclose(a[0], obs["adversary_0"], atol=1e-6)
            expected = np.concatenate([obs[k] for k in env.possible_agents[1:]])
            np.testing.assert_allclose(b[0], expected, atol=1e-6)
            acts = {k: int(rng.integers(5)) for k in env.possible_agents}
            obs, r, _, _, _ = env.step(acts)
            team = acts["agent_0"]
            if name == "adversary":
                team = team * 5 + acts["agent_1"]
                assert r["agent_0"] == r["agent_1"]
            raw = w.step(np.array([acts["adversary_0"]]), np.array([team]))
            np.testing.assert_allclose(
                raw[0], [r["adversary_0"], r["agent_0"]], atol=1e-7
            )
        assert not env.agents
    env.close()


@pytest.mark.parametrize("name", ["push", "tag", "adversary"])
@pytest.mark.parametrize("seat", [0, 1])
def test_relative_roles_and_switch(name, seat):
    g = Particles(name, seat, protocol("particles", True))
    P = [g.rule(0), g.rule(0, 51)]
    Q = [g.style(1, i, "test", i) for i in range(4)]
    pi = g.route(0, P[0], P, Q, np.ones(4) / 4, 212)
    ids = np.arange(64) % 4
    a = [np.zeros(64, int), ids]
    view = []
    score, _, raw = g.play([[pi], Q], a, np.random.default_rng(31), views=view)
    assert np.isfinite(raw).all() and np.isfinite(score).all()
    inv = Particles(name, 1 - seat, g.spec)
    reverse, _, _ = inv.play([Q, [pi]], a[::-1], np.random.default_rng(31))
    np.testing.assert_allclose(reverse, -score, atol=1e-9)
    assert view[0].shape == (64, 3 * g.games[0].obs_dim)
    assert pi.choose(view[0]).max() < 2
    # The goal-only data never move to the hidden-goal adversary.
    if name in ("push", "adversary"):
        w = World(name, 4, np.random.default_rng(9))
        obs = w.observe()
        w.target = w.target + 1.0
        updated = w.observe()
        assert np.array_equal(updated[0], obs[0])
        assert not np.array_equal(updated[1], obs[1])
