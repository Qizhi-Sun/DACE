"""No model fitting in exact audits. Check both seats, perfect recall and LP feasibility."""

import numpy as np
import pytest
from experiments.generalization.run import jobs, protocol
from experiments.generalization.discrete import Discrete
from experiments.joint import Pool


@pytest.mark.parametrize("name", ["goof", "dice"])
def test_game(name):
    g = Discrete(name, 1, protocol("cards", True))
    P = [g.rule(0), g.rule(0, 2)]
    Q = [g.rule(1), g.rule(1, 3)]
    matrix = g.matrix(P, Q, 8192, 4)
    S = Pool(P, Q, Q, matrix, matrix, np.array([1.0, 0]), None)
    gain, full, exploit = g.frozen_audit(S, np.eye(2))
    assert np.allclose([gain[0], full[0], exploit[0]], 0)
    assert abs(gain[1] - (matrix[1, 1] - matrix[0, 1])) < 0.06
    assert len(g.sides[0].previous) == (130 if name == "goof" else 330)
    _, (X, _, _, _), extra = g.solve(S, None, 6)
    assert len(extra) == len(Q)
    assert ((S.p - X) @ matrix).max() < 0.025001
    for a in [*extra, g.stitch(S, P[1], Q, np.array([0.5, 0.5]), 12)]:
        assert np.allclose(a.probs.sum(1), 1)
    assert (full >= exploit - 1e-6).all()


def test_graph():
    for family, count in [("cards", 260), ("particles", 390)]:
        spec = protocol(family, False)
        graph = jobs(spec)
        assert len(graph) == count
        assert all(dep in graph for deps in graph.values() for dep in deps)
        assert spec["blocks"] == 3 * (2 * spec["pairs"] + 1)
        assert spec["steps"] % spec["rollout"] == 0
