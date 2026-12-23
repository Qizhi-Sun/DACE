import numpy as np
import pytest
from dace.engine import Game, rule_policy
from dace.lp import InfeasibleFrontier
from experiments.study.run import jobs
from experiments.study.setup import settings, SEEDS, DEV
from experiments.study.offline import solve
from experiments.study.report import inference
from experiments.study.online import Swap
from experiments.study.train import PAIR


def test_study_dependencies_and_budget():
    cfg = settings(False)
    graph = jobs(cfg)
    assert cfg["games"] == ["leduc_poker"]
    assert len(SEEDS) == 12 and not set(SEEDS).intersection(DEV)
    assert len(set(PAIR.values())) == 4
    assert (cfg["warm"] + cfg["blocks"]) * 2 * cfg["steps"] == 30_200_000
    selection = ("select", 0, 0)
    assert len(graph[selection]) == len(DEV) * cfg["repeats"]
    for s in SEEDS:
        for j in range(cfg["repeats"]):
            assert selection in graph["offline", s, j]
            assert ("mirror", s, 0) in graph["expand", s, j]
            assert ("warm", s, 0) in graph["expand", s, j]
            assert graph["sp", s, j] == []
    done = set()
    while len(done) < len(graph):
        ready = {k for k, parents in graph.items() if set(parents) <= done} - done
        assert ready
        done.update(ready)


def test_external_floor_reports_infeasible():
    m = np.array([[0.0, 0.0], [0.1, -0.2]])
    with pytest.raises(InfeasibleFrontier):
        solve(m, np.ones((2, 1)), np.array([0.2, 0.2]))
    x = solve(m, np.eye(2), np.array([0.0, -0.1]))
    np.testing.assert_allclose(x, [[1.0, 0.0], [0.5, 0.5]])


def test_paired_intervals_use_seed_differences():
    out = inference(np.ones(12))
    assert out["lo"] == out["hi"] == 1
    assert out["p"] == pytest.approx(2 / 4096)


def test_mirrored_first_player():
    a, b = Game("leduc_poker"), Game("leduc_poker", {"starting_player": 1})
    s, t = a.reset(0), b.reset(0)
    # Exchange private cards along with the seats.
    for i in [0, 2]:
        s.apply_action(i)
    for i in [2, 0]:
        t.apply_action(i)
    assert (s.current_player(), t.current_player()) == (0, 1)
    p = rule_policy(a, "swap", 10)
    o, mask = a.inputs(s, 0)
    v, legal = b.inputs(t, 1)
    np.testing.assert_allclose(
        p.batch_probs(o[None], mask[None]), Swap(p).batch_probs(v[None], legal[None])
    )
