from pathlib import Path
import numpy as np
import pytest
from dace.engine import Game, rule_policy, save_policy, load_policy
from experiments.conditional.expand import allocate, schedule
from experiments.conditional.sampling import Samples
from experiments.conditional.solver import RiskLP
from experiments.conditional.run import protocol, jobs, ARMS
from experiments.study.setup import SEEDS, DEV


def test_design():
    spec = protocol()
    assert not set(spec["seeds"]).intersection((*DEV, *SEEDS))
    assert (spec["warm"] + spec["blocks"]) * 2 * spec["steps"] == 30_200_000
    graph = jobs(spec)
    assert len(graph) == 146
    assert len(graph["report", 0, 0]) == 10
    for k, parents in graph.items():
        assert all(j in graph for j in parents)
        if k[0] in ARMS:
            assert parents == [("warm", k[1], 0)]
    order = list(range(17)) * 3
    h = [dict(k=k, delta=[float(k)]) for k in order[:39]]
    assert schedule(order, h[:38], spec) == order[38]
    assert schedule(order, h, spec) == 16


def test_priced_dual_and_cap():
    loss = np.array([[0.0, 0.02]])
    extra = np.array([[0.0, 0.10]])
    c = np.array([0.0, 0.08])
    lp = RiskLP(loss, 0.025, extra, 0.5)
    np.testing.assert_allclose(lp.solve(c), [0, 1])
    assert lp.nu.sum() == pytest.approx(0.5)
    assert lp.value == pytest.approx(0.03)
    np.testing.assert_allclose(RiskLP(loss, 0.025, extra, 1.0).solve(c), [1, 0])
    np.testing.assert_allclose(
        RiskLP(loss, 0.025, extra, 0.5, 0.05).solve(c), [0.5, 0.5]
    )
    for mode in ("dual", "shuffle", "equal"):
        w = allocate(np.array([1.0, 0]), np.array([0.0, 0.5]), mode, 1)
        np.testing.assert_allclose([w[0], w[1:3].sum(), w[3:].sum()], [0.4, 0.4, 0.2])


def test_switch_information_and_persistence(tmp_path: Path):
    game = Game("leduc_poker", {})
    batch = Samples(game, 4_000_000, 22)
    for side in batch.sides:
        assert len(side.groups) == 150
        assert len(side.nodes) == 468
        actors = [rule_policy(game, str(i), i) for i in range(4)]
        Q = side.plans(actors)
        D = np.random.default_rng(4).normal(size=(3, Q.shape[1]))
        scores = {}
        for mode in ("whole", "board", "private", "both"):
            y = side.combine(Q, D, mode)
            for parent, ids, _, _ in side.nodes.values():
                np.testing.assert_allclose(y[:, ids].sum(1), y[:, parent], atol=1e-7)
            scores[mode] = (y * D).sum(1)
            a = side.actor(game, y[0], "sample")
            save_policy(a, tmp_path / "policy.pt")
            restored = load_policy(tmp_path / "policy.pt")
            np.testing.assert_allclose(side.plans([restored])[0], y[0], atol=1e-6)
        for a, b in [
            ("both", "board"),
            ("both", "private"),
            ("board", "whole"),
            ("private", "whole"),
        ]:
            assert (scores[a] + 1e-7 >= scores[b]).all()
