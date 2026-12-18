"""Regression tests for the actual per-hand distribution and its independent audit."""
import numpy as np
import pytest
import torch

from dace.deployment import OnlineAgent, agent_factory
from dace.engine import Game, rule_policy
from dace.poker import ActorPolicy, ExactResponse, audited_worst


class Predictor:
    def initial(self, batch):
        return 0.

    def advance(self, z, trajectory, idx, reward):
        return reward

    def predict(self, z):
        return torch.tensor([[0., .4, .3] if z > 0 else [0., .3, .4]])


def test_no_history_optimizes_from_first_hand_without_consuming_feedback():
    class EmptyHistoryPredictor(Predictor):
        def advance(self, *args):
            raise AssertionError('No-history must never consume a trajectory')

    matrix = np.array([[0., 0.], [-.2, .3], [.3, -.2]])
    make = agent_factory(range(3), matrix, dict(anchor=[1.]), [EmptyHistoryPredictor()],
                         'no_history', 0.)
    for seed in (7, 8):
        agent = make(seed)
        for reward in (1., -1., .5):
            _, x = agent.begin_episode()
            np.testing.assert_allclose(x, [0., .4, .6])
            assert agent.last_lp['value'] == pytest.approx(.36)
            agent.end_episode([], reward)
        agent.reset()
        np.testing.assert_allclose(agent.begin_episode()[1], [0., .4, .6])


def make_agent(**extra):
    # Either specialist alone violates one column. Together they beat the anchor.
    matrix = [[0., 0.], [-.2, .3], [.3, -.2]]
    snapshot = dict(anchor=[1.], x_ne=[0., .5, .5], **extra)
    return agent_factory(range(3), matrix, snapshot, [Predictor()], 'lp', 0.)


def test_full_population_reoptimized_after_each_settled_hand():
    factory = make_agent()
    agent = factory(42)
    actor, x = agent.begin_episode()
    assert actor == 0 and agent.last_lp is None
    np.testing.assert_array_equal(x, [1., 0., 0.])
    with pytest.raises(RuntimeError):
        agent.begin_episode()
    for reward, expected in [(1., [0., .6, .4]), (-1., [0., .4, .6])]:
        agent.end_episode([], reward)
        actor, x = agent.begin_episode()
        assert actor in (1, 2)
        np.testing.assert_allclose(x, expected)
        assert agent.last_lp['value'] == pytest.approx(.36)
        assert np.all(x @ agent.M >= agent.floor - 1e-9)
    other = factory(43)
    assert other.steps == 0 and other.errors == []
    np.testing.assert_array_equal(other.begin_episode()[1], [1., 0., 0.])


def test_failure_falls_back_for_one_hand_and_records_cause(monkeypatch):
    agent = make_agent()(9)
    agent.begin_episode()
    agent.end_episode([], 1.)

    def fail(*args):
        raise ArithmeticError("solver residual")

    with monkeypatch.context() as patch:
        patch.setattr("dace.deployment.solve_frontier", fail)
        np.testing.assert_array_equal(agent.begin_episode()[1], [1., 0., 0.])
        assert agent.errors == [agent.last_lp] == [dict(episode=2, error="solver residual")]
    agent.end_episode([], 1.)
    np.testing.assert_allclose(agent.begin_episode()[1], [0., .6, .4])
    assert len(agent.errors) == 1


def test_reject_old_candidate_snapshot():
    with pytest.raises(ValueError, match="frozen candidate"):
        make_agent(screening={})


@pytest.mark.parametrize("name", ["kuhn_poker", "leduc_poker"])
def test_batched_audit_agrees_with_independent_open_spiel_response(name):
    game = Game(name)
    actors = [rule_policy(game, str(i), 13 + i) for i in range(3)]
    solver = ExactResponse(game, actors)
    wrapped = [ActorPolicy(game, actor) for actor in actors]
    x = np.array([[1., 0., 0.], [0., .6, .4], [.2, .5, .3]])
    worst = [audited_worst(game, wrapped, row) for row in x]
    np.testing.assert_allclose(solver.minimum(x), worst, atol=1e-7)
    loss = -solver.minimum(x - x[0])
    assert loss[0] == 0.
    assert np.all(loss >= worst[0] - np.array(worst) - 1e-7)


def test_first_episode_and_bandit_feedback():
    M = np.array([[1., -1.], [-1., 1.]])
    agent = OnlineAgent(range(2), M, None, 0., None, 'exp3',
                        np.random.default_rng(42))
    choice, x = agent.begin_episode()
    np.testing.assert_allclose(x, [.5, .5])
    agent.end_episode(None, 1.)
    _, adapted = agent.begin_episode()
    assert adapted[choice] > .5
    agent.reset()
    np.testing.assert_allclose(agent.begin_episode()[1], x)

@pytest.mark.parametrize('mode,expected', [('uniform', [.5, .5]), ('selfplay', [0., 1.])])
def test_fixed_baselines_use_declared_strategy_from_first_episode(mode, expected):
    M = np.array([[1., 1.], [0., 0.]])
    agent = OnlineAgent(range(2), M, None, 0., None, mode,
                        np.random.default_rng(54))
    np.testing.assert_array_equal(agent.anchor, [1., 0.])
    for _ in range(3):
        np.testing.assert_array_equal(agent.begin_episode()[1], expected)
        agent.end_episode(None, .4)
