import numpy as np
import pytest

from experiments.conditional.evidence import EvidenceSelector, evidence
from experiments.conditional.solver import RiskLP
from dace.engine import Game, uniform_policy, rule_policy, play
from types import SimpleNamespace


@pytest.mark.parametrize("mode", ["menu", "belief", "gate", "guarded", "cautious"])
def test_observe_then_choose(mode):
    game = Game("leduc_poker", {})
    u = uniform_policy(game, "uniform")
    r = rule_policy(game, "other", 312)
    w = SimpleNamespace(T=[u, r], Q=[u], M=np.array([[0.0]]))
    lookup = evidence(game, w, [r], 200000, 17)
    table = np.array([[0.1, 0.7], [0.9, 0.1]])
    solver = RiskLP(np.array([[0.0, 0.05]]), 0.025, np.array([[0.0, 0.05]]), 0.5)
    sel = EvidenceSelector(lookup, table, solver, mode)
    sel.reset(2)
    obs, _ = play(game, u, r, 2)
    assert obs[-1].tobytes() in lookup[0]
    played = np.stack([obs, obs])
    played[1, -1, :] = -123
    sel.observe(played, np.array([len(obs) - 1] * 2))
    np.testing.assert_allclose(sel.mass[1], sel.start)
    np.testing.assert_allclose(sel.mass.sum(1), 1.0)
    sel.mass[0] = [0.1, 0.7, 0.1, 0.05, 0.05]
    x = sel.select(table)
    np.testing.assert_allclose(x.sum(1), 1.0)
    assert np.all(x >= 0) and (solver.loss @ x.T).max() <= solver.bound + 1e-7
    if mode in ("guarded", "gate"):
        np.testing.assert_allclose(
            sel.weights(table)[0, -1 if mode == "guarded" else 1], 0.7
        )
    sel.reset(2)
    np.testing.assert_allclose(sel.mass, np.tile(sel.start, (2, 1)))
