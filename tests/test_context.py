from types import SimpleNamespace

import numpy as np
import pytest

from dace.opponents import fixed, switching
from dace.context import OnlineAgent


def policy(name):
    return SimpleNamespace(policy_id=name)


def test_frozen_selection_uses_only_reviewed_mixtures(monkeypatch):
    import torch
    from dace.evaluation import factory
    matrix = np.array([[.6, .3], [.2, .5]])
    state = dict(anchor=[1.], screening=dict(sigma=.1, options=[[1., 0.], [.8, .2]]))
    model = [SimpleNamespace(initial=lambda n: None, predict=lambda z: torch.tensor([[0., 1.]]),
                             advance=lambda *args: None)]
    pool = [policy('a'), policy('b')]
    def no_online_solve(*args):
        pytest.fail('A frozen library must not invoke the online LP')
    monkeypatch.setattr('dace.context.frontier', no_online_solve)
    agent = factory(pool, matrix, state, model, 'lp', .1)(42)
    np.testing.assert_allclose(agent.floor, [.5, .2])
    np.testing.assert_allclose(agent.begin_episode()[1], [1., 0.])
    agent.end_episode(None, .4)
    np.testing.assert_allclose(agent.begin_episode()[1], [.8, .2])
    with pytest.raises(ValueError, match='another risk budget'):
        factory(pool, matrix, state, model, 'lp', .2)
    state['screening']['options'][1] = [0., 1.]
    with pytest.raises(ValueError, match='Invalid frozen'):
        factory(pool, matrix, state, model, 'lp', .1)


def test_switch_after_sixteen_and_reset():
    a, b = policy('a'), policy('b')
    opp = switching(a, b, 'switch', 'line', 'fixed_switch')
    state = opp.start(12)
    for _ in range(16):
        assert state.policy is a
        state.update(None, 0.)
    assert state.policy is b
    assert state.fork(1).policy is b
    assert opp.start(12).policy is a


def test_hazard_continuations_redraw_only_unresolved_transition():
    a, b = policy('a'), policy('b')
    state = switching(a, b, 'h', 'l', 'hazard').start(0)
    assert state.policy is a
    state.update(None, -1.)
    draws = [state.fork(seed).policy for seed in range(200)]
    assert 5 < sum(p is b for p in draws) < 40
    chosen = state.policy
    assert all(state.fork(seed).policy is chosen for seed in range(20))


def test_first_episode_and_bandit_feedback():
    M = np.array([[1., -1.], [-1., 1.]])
    agent = OnlineAgent([policy('a'), policy('b')], M, None, 0., None, 'exp3',
                        np.random.default_rng(42))
    choice, x = agent.begin_episode()
    np.testing.assert_allclose(x, [.5, .5])
    agent.end_episode(None, 1.)
    _, adapted = agent.begin_episode()
    assert adapted[choice] > .5
    agent.reset()
    np.testing.assert_allclose(agent.begin_episode()[1], x)


def test_context_encoder_learns_frozen_policy_rows(tmp_path):
    from dace.context import train_context, load_context
    from dace import engine
    game = SimpleNamespace(feature_dim=3)
    P = [policy('a'), policy('b')]
    def opponents(prefix):
        return [fixed(policy(prefix), prefix, prefix, 'rule')]
    train, val = opponents('train'), opponents('val')
    cfg = dict(device='cpu', exact_payoffs=False, context=dict(
        id_dim=4, hidden_dim=8, batch=4, matches=2, horizon=3, prefixes=[0, 1, 2],
        continuations=2, label_episodes=4, epochs=2, lr=.001, ensemble=2))
    M = np.array([[1., -1.], [-1., 1.]])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(engine, 'play', lambda g,a,b,s: (np.ones((2, 3), dtype=np.float32), .4))
        mp.setattr(engine, 'payoff', lambda g,a,b,s,episodes,exact: (.4, 0., episodes))
        train_context(game, P, [], M, train, val, cfg, 7, tmp_path)
    model = load_context(game, P, cfg, tmp_path)
    agent = OnlineAgent(P, M, None, .1, model, 'lp', np.random.default_rng(2))
    agent.begin_episode()
    agent.end_episode(np.ones((3, 3)), .4)
    _, x = agent.begin_episode()
    assert (x @ M).min() >= -.100001
    assert agent.prediction.shape == (2,)
    # Public IDs can select an ordered subset of predictions at a cold start.
    cold = model.predict([], ['a', 'b'])
    np.testing.assert_allclose(model.predict([], ['b']), cold[1:])
    with pytest.raises(ValueError, match='population'):
        load_context(game, P[::-1], cfg, tmp_path)


def test_offline_and_incremental_encoder_agree_for_variable_histories():
    import torch
    from dace.context import Predictor
    model = Predictor(5, 3, 9, 4).eval()
    rng = np.random.default_rng(13)
    h = [(rng.random((n, 5)), i, .2) for i,n in enumerate([1, 3, 2])]
    histories = [[], h[:2], h]
    with torch.no_grad():
        expected = model.encode(histories)
        for i, prefix in enumerate(histories):
            z = model.initial(1)
            for event in prefix:
                z = model.advance(z, *event)
            torch.testing.assert_close(expected[i], z[0])


def test_conditional_labels_use_independent_draws_and_leave_history_intact(monkeypatch):
    from dace import engine
    from dace.context import _labels
    a, b = policy('a'), policy('b')
    state = switching(a, b, 'h', 'l', 'hazard').start(0)
    state.update(None, 0.)
    seeds = []
    def simulate(game, actor, opponent, seed):
        seeds.append(seed)
        return None, float(opponent is b)
    monkeypatch.setattr(engine, 'play', simulate)
    targets = _labels(None, [a, b], state, 48, 512)
    assert np.all((targets > .04) & (targets < .18))
    assert len(set(seeds)) == 1024
    assert state.pending_hazard and not state.second


def test_context_group_split_precedes_collection():
    from dace.context import train_context
    p = policy('a')
    with pytest.raises(ValueError, match='lineage'):
        train_context(None, [p], [], None, [fixed(p, 'a', 'shared', 'train')],
                      [fixed(p, 'b', 'shared', 'val')], {}, 0, None)


@pytest.mark.parametrize('mode,expected', [('uniform', [.5, .5]), ('selfplay', [0., 1.])])
def test_fixed_baselines_use_declared_strategy_from_first_episode(mode, expected):
    M = np.array([[1., 1.], [0., 0.]])
    agent = OnlineAgent([policy('a'), policy('b')], M, None, 0., None, mode,
                        np.random.default_rng(54))
    np.testing.assert_array_equal(agent.x_nash, [1., 0.])
    for _ in range(3):
        np.testing.assert_array_equal(agent.begin_episode()[1], expected)
        agent.end_episode(None, .4)


@pytest.mark.parametrize('name', ['kuhn_poker', 'leduc_poker'])
def test_exact_reward_law_against_recursive_open_spiel_traversal(name):
    from collections import defaultdict
    from dace.engine import Game, payoff, rule_policy
    from dace.poker import PokerRewardLaws
    game = Game(name)
    actors = [rule_policy(game, str(i), 13 + i) for i in range(2)]
    exact = defaultdict(float)
    def visit(state, reach):
        if state.is_terminal():
            exact[state.returns()[0] / game.scale] += reach
            return
        if state.is_chance_node():
            edges = state.chance_outcomes()
        else:
            player = state.current_player()
            probs = actors[player].probs(*game.inputs(state, player))
            edges = [(a, probs[a]) for a in state.legal_actions()]
        for action, p in edges:
            visit(state.child(action), reach*p)
    visit(game.game.new_initial_state(), 1.)
    laws = PokerRewardLaws(game)
    rewards, cdf = laws.distribution(*actors)
    prob = np.diff(np.r_[0., cdf])
    np.testing.assert_allclose(rewards, sorted(exact))
    np.testing.assert_allclose(prob, [exact[v] for v in rewards], atol=1e-13)
    mean, var, _ = payoff(game, *actors, 1, 1, exact=True)
    np.testing.assert_allclose([prob @ rewards, prob @ (rewards-mean)**2], [mean, var])
    assert laws.distribution(*actors)[1] is cdf


def test_conditional_poker_sampling_counts_do_not_include_simulated_episodes():
    from dace.context import collect
    from dace.engine import Game, rule_policy
    game = Game('kuhn_poker')
    a, b = [rule_policy(game, str(i), i) for i in range(2)]
    opponent = switching(a, b, 'switching1', 'train', 'hazard')
    cfg = dict(exact_payoffs=True, context=dict(horizon=3, prefixes=[0, 1, 2], matches=4,
                                                continuations=32, label_episodes=256))
    cost = {}
    data = collect(game, [a, b], [opponent], [.5, .5], cfg, 11, stats=cost)
    assert len(data) == cost['behavior_episodes'] == 12
    assert cost['continuation_episodes'] == 0
    assert cost['continuation_reward_draws'] == 12 * 32 * 2
    assert cost['reward_law_enumerations'] == 4


def test_markov_continuation_counts_include_executed_decision_steps():
    from dace.context import collect
    from dace.engine import Game, rule_policy
    game = Game('markov_soccer', {'horizon': 4})
    a, b = [rule_policy(game, str(i), i) for i in range(2)]
    opponent = switching(a, b, 'switching', 'train', 'adaptive')
    cfg = dict(exact_payoffs=False, context=dict(horizon=3, prefixes=[0, 1], matches=1,
                                                 continuations=4, label_episodes=4))
    cost = {}
    data = collect(game, [a, b], [opponent], [.5, .5], cfg, 7, stats=cost)
    assert len(data) == 2
    assert cost['continuation_episodes'] == 2 * 2 * 4
    assert cost['continuation_decision_steps'] >= cost['continuation_episodes']
    assert cost['behavior_decision_steps'] >= 3
    assert cost['continuation_reward_draws'] == cost['reward_law_enumerations'] == 0
