import numpy as np
import pytest

from dace.engine import Game, rule_policy, uniform_policy
from dace.poker import ExactResponse
from experiments.robust import LeducForm, restricted_rnr
from experiments.compare_robust import PlanPolicy, inputs


@pytest.fixture(scope="module")
def form():
    return LeducForm(Game("leduc_poker"))


def test_matrix_rnr_hidden_branch():
    M = np.array([[1.0, -1.0], [-1.0, 1.0]])
    T = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert np.allclose(restricted_rnr(M, T, 0), 0.5)
    assert np.allclose(restricted_rnr(M, T, 0.8), np.eye(2))
    with pytest.raises(ValueError):
        restricted_rnr(M, T, -1.0)


def test_leduc_full_response_and_signed_loss(form):
    game = form.game
    u = uniform_policy(game, "unif")
    a = rule_policy(game, "r", 11)
    rival = form.plans(1, [u])[0]
    x = form.rnr(rival, 0)
    assert form.values(x)[0, 0] == pytest.approx(-0.00658511, abs=1e-7)
    own = form.plans(0, [u, a])
    reference = ExactResponse(game, [u, a])
    W = np.array([[1.0, 0.0], [0.5, 0.5], [-1.0, 1.0]])
    assert np.allclose(reference.minimum(W), form.values(W @ own)[0])
    scores = []
    risks = []
    for p in [0.0, 0.2, 0.5, 0.95, 1.0]:
        strategy = form.rnr(rival, p)
        scores.append(strategy @ (form.A @ rival))
        risks.append(-form.values(strategy)[0, 0])
    assert np.all(np.diff(scores) >= -1e-7) and np.all(np.diff(risks) >= -1e-7)


def test_ox_weighted_margin_and_behavior_roundtrip(form):
    g = form.game
    a = rule_policy(g, "a", 1)
    b = rule_policy(g, "b", 2)
    blueprint = form.plans(0, [a])[0]
    targets = form.plans(1, [a, b])
    X = form.ox(blueprint, targets)
    assert np.allclose(X[:, form.early], blueprint[form.early])
    margin = form.H @ (form.values(X) - form.values(blueprint))
    assert margin.min() >= -1e-7
    assert np.all((margin.T * targets[:, form.pre]).sum(axis=1) > 1e-6)
    assert (form.values(X)[0] >= form.values(blueprint)[0] - 1e-7).all()
    obs = inputs(g)
    policies = [PlanPolicy(form, x, obs) for x in X]
    np.testing.assert_allclose(form.plans(0, policies), X, atol=1e-7)
