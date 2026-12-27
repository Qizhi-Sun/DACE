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


def test_switch_matching_and_shuffle():
    from experiments.conditional.ablation import jobs as followup

    graph = followup(protocol())
    assert len(graph) == 42
    assert graph["evaluate", 1203, 1] == [
        ("switch_equal", 1203, 1),
        ("switch_shuffle", 1203, 1),
    ]
    assert len(graph["primary", 0, 0]) == 10
    assert len(graph["report", 0, 0]) == 11
    assert not any(j[0] in ("switch", "warm") for j in graph)
    # Current LP implies 0.8 and 0.2. Match the reference's 1 and 0.5 instead.
    mu, nu = np.array([0.6, 0.0, 0.2]), np.array([0, 0, 0.2, 0.0])
    args = (123, (1.0, 0.5))
    equal = allocate(mu, nu, "equal", *args)
    np.testing.assert_allclose(equal, [0.4] + [0.4 / 3] * 3 + [0.05] * 4)
    shuffled = allocate(mu, nu, "shuffle", *args)
    np.testing.assert_allclose(np.sort(shuffled[1:4]), [0, 0.1, 0.3])
    np.testing.assert_allclose(np.sort(shuffled[4:]), [0, 0, 0, 0.2])
    assert not np.allclose(shuffled, allocate(mu, nu, "dual", *args))
    np.testing.assert_array_equal(shuffled, allocate(mu, nu, "shuffle", *args))
    fallback = allocate(mu * 0, nu, "shuffle", *args)
    np.testing.assert_allclose(fallback[1:4], np.full(3, 0.4 / 3))
    none = allocate(mu, nu, "equal", 0, (0, 0))
    np.testing.assert_allclose(none, [1] + [0] * 7)


def test_unknown_retries_once_without_changing_lp():
    from unittest.mock import Mock

    lp = RiskLP(np.array([[0.0, 0.02]]), 0.025, np.empty((0, 2)), 0.5)
    h = lp.model.h
    proxy = lp.model.h = Mock(wraps=h)
    unknown = type(lp.model.optimal).kUnknown
    proxy.getModelStatus.side_effect = [unknown, lp.model.optimal]
    np.testing.assert_allclose(lp.solve(np.array([0.0, 1.0])), [0, 1])
    proxy.clearSolver.assert_called_once()
    assert proxy.run.call_count == 2
    proxy.getModelStatus.side_effect = lambda: unknown
    with pytest.raises(RuntimeError, match="Unknown"):
        lp.solve(np.array([0.0, 1.0]))
    assert proxy.run.call_count == 4


def test_switch_training_reference(tmp_path):
    from unittest.mock import Mock
    from dace.experiment import json_file
    from experiments.conditional.expand import Guided

    trainer = Guided(Mock(), {}, protocol(), tmp_path)
    json_file(
        tmp_path / "000_row.json",
        dict(
            key=123,
            k=7,
            mode="switch",
            dual_original=1.0,
            dual_added=0.5,
            segments=[dict(target=0.4, stitched=0.2)],
        ),
    )
    mu, nu = np.array([0.0, 0.0]), np.array([0.0, 0.1, 0.3])
    weights, record = trainer.training_weights(101, "switch_shuffle", 7, 123, mu, nu)
    assert record["uniform_fallback"]
    np.testing.assert_allclose(weights[:3], [0.4, 0.2, 0.2])
    np.testing.assert_allclose(np.sort(weights[3:]), [0, 0.05, 0.15])
    with pytest.raises(ValueError, match="Unpaired"):
        trainer.training_weights(101, "switch_shuffle", 6, 123, mu, nu)
    np.testing.assert_allclose(
        trainer.training_weights(101, "switch", 7, 123, mu, nu)[0],
        np.r_[1, mu, nu] / 1.4,
    )
