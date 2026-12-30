import numpy as np
import pandas as pd
from experiments.conditional import pricing as p
from experiments.conditional.solver import RiskLP
from experiments.conditional.sensitivity import paired, protocol, jobs


def test_each_target_has_three_information_levels():
    q, w = p.contexts(17)
    np.testing.assert_allclose(q.sum(axis=1), 1.0)
    np.testing.assert_allclose(w @ q, np.full(17, 1 / 17))
    for k in range(17):
        assert sorted(p.focal(17, k, j) for j in range(3)) == [0, 1 + k, 18 + k]


def test_primal_dual_weights_predict_change_to_lp_value():
    before = RiskLP(np.zeros((1, 1)), 0.025, np.zeros((1, 1)), 0.5)
    R = np.array([[0.0, 0.0], [0.30, 0.40]])

    def extended(a=0, b=0):
        return RiskLP(
            np.array([[0.0, 0.05 - a]]), 0.025, np.array([[0.0, 0.01 - b]]), 0.5
        )

    model = extended()
    weights, log = p.price("priced", 42, 0, before, model, R[:1], R)
    assert not log["fallback"]
    np.testing.assert_allclose(log["total_mass"], 0.5)
    q, w = p.contexts(2)

    def value(lp, Y):
        return w @ lp.batch(Y @ q.T)[3]

    step = 1e-7
    # Two target payoffs, then one long and one temporary opponent payoff.
    diff = [value(model, R + np.array([[0.0, 0.0], step * v])) for v in np.eye(2)]
    diff += [value(extended(step, 0), R), value(extended(0, step), R)]
    gradient = (np.array(diff) - value(model, R)) / step
    np.testing.assert_allclose(gradient / gradient.sum(), weights, atol=2e-6)


def test_controls_isolate_pairing_and_budget():
    q = np.array([0.1, 0.9])
    a, b = np.arange(1.0, 7.0), np.arange(5.0)
    values = {mode: p.distribute(mode, q, a, b, 120) for mode in p.RULES}
    for mode in ("scrambled", "diffuse"):
        for s in (slice(2), slice(2, 8), slice(8, None)):
            np.testing.assert_allclose(values[mode][s].sum(), values["priced"][s].sum())
        assert not np.allclose(values[mode], values["priced"])
    for mode in ("blind", "unpriced"):
        np.testing.assert_allclose(
            values[mode], p.distribute(mode, q, a * 100, b * 0, 1)
        )
    np.testing.assert_allclose(
        np.sort(values["scrambled"][2:8]), np.sort(values["priced"][2:8])
    )


def test_mass_weighting_and_no_entry_fallback():
    zero = np.zeros((1, 1))
    before = RiskLP(zero, 0.025, zero, 0.5)
    after = RiskLP(np.zeros((1, 2)), 0.025, np.zeros((1, 2)), 0.5)
    R = np.array([[0.0, 0.0], [1.0, -2.0]])
    _, log = p.price("priced", 123, 2, before, after, R[:1], R)
    assert not log["fallback"]
    assert log["target_direction"][0] > 0.85
    R[-1, :] = -1.0
    for rule in p.RULES:
        weights, log = p.price(rule, 123, 2, before, after, R[:1], R)
        assert log["fallback"]
        np.testing.assert_allclose(log["target_direction"], [0.25, 0.75])
        np.testing.assert_allclose(weights.sum(), 1.0)


def test_paired_seed_statistics_and_study_graph():
    spec = protocol()
    graph = jobs(spec)
    assert len(graph["primary", 0, 0]) == 5
    assert len(graph["curves", 1401, 0]) == len(spec["arms"]) == 9
    data = pd.DataFrame(
        [
            dict(group="target", seed=i, arm=arm, gain=i + int(arm == "priced"))
            for i in range(5)
            for arm in ("priced", "unpriced")
        ]
    )
    row = paired(data, ["group"], ["gain"]).iloc[0]
    assert row.group == "target" and row.n == 5 and row.difference == 1
