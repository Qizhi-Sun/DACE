import numpy as np
import pytest

from dace.lp import InfeasibleFrontier, frontier, nash, relative_floor, solve_frontier
from dace.scheduler import TaskScheduler
from dace import checkpoints as store


def test_column_floors_padding_and_dual_certificate():
    # The active constraint has a nonzero floor. The other column is slack.
    M = np.array([[-.3, .05], [.2, .1]])
    c = np.array([.6, .1])
    L = relative_floor(M, [.2, .8], .05)
    np.testing.assert_allclose(L, [.05, .04])
    s = solve_frontier(M, c, L)
    np.testing.assert_allclose(s.x, [.3, .7])
    np.testing.assert_allclose(s.mu, [1., 0.])
    assert s.value == pytest.approx(s.eta - L @ s.mu)
    np.testing.assert_allclose((s.x @ M - L) * s.mu, 0., atol=1e-9)
    bigger = np.array([[-.3, .05, .4], [.2, .1, .1], [1., 1., 1.]])
    np.testing.assert_allclose(relative_floor(bigger, [.2, .8], .05), [*L, .11])
    with pytest.raises(InfeasibleFrontier):
        solve_frontier(M, c, [.21, 0])
    for bad in ([[.1, .2]], [.1], [.1, np.nan]):
        with pytest.raises(ValueError):
            solve_frontier(M, c, bad)
    for anchor in ([1., .1], [1.1, -.1], [0., 0., 1.]):
        with pytest.raises(ValueError):
            relative_floor(M, anchor, 0.)


def test_lp_drives_real_ppo_then_challenges_and_resumes(tmp_path, monkeypatch):
    from dace import population as pop
    from dace.engine import Game, rule_policy
    from dace.experiment import config
    from dace.lp import padded_anchor

    cfg = config('configs/leduc_dace_smoke.yaml')
    cfg.update(game='kuhn_poker', expansion_blocks=2, br_steps=64)
    game = Game(cfg['game'])
    targets = [rule_policy(game, f't{i}', i) for i in range(2)]
    # Inject deterministic payoffs only. Keep the actual optimizer, LP and checkpoints.
    # Warm Nash = (.5, .5). Maximizing the first actor's share binds risk column 1.
    original = pop._update_tables
    def warm_tables(*args):
        data, count = original(*args)
        if len(args[3]) == 1:
            return data, count
        data['M'][:2, :2] = [[1., -1.], [-1., 1.]]
        data['R'][:2, :] = [[1.], [0.]]
        return data, count
    monkeypatch.setattr(pop, '_update_tables', warm_tables)
    real_br = pop.train_br
    calls = []
    def record(game, opponents, probs, player, steps, seed, cfg, policy_id, **kwargs):
        if 'adaptive_a' in policy_id:
            calls.append(([p.policy_id for p in opponents], np.array(probs)))
        return real_br(game, opponents, probs, player, steps, seed, cfg, policy_id, **kwargs)
    monkeypatch.setattr(pop, 'train_br', record)
    real_challenge = pop.train_relative_rival
    def interrupt(*args):
        if 'risk_b' in args[-1]:
            raise KeyboardInterrupt
        return real_challenge(*args)
    monkeypatch.setattr(pop, 'train_relative_rival', interrupt)
    args = game, cfg, 'dace', 11, tmp_path, targets
    with pytest.raises(KeyboardInterrupt):
        pop.train_population(*args)
    assert len(calls) == 1
    monkeypatch.setattr(pop, 'train_relative_rival', real_challenge)
    pop.train_population(*args)
    snapshots = store.population_checkpoints(tmp_path)
    assert [s['stage'] for s in snapshots] == ['init', 'warm'] + ['adaptive_a', 'risk_actor', 'risk_b']*2
    assert all(s['anchor'] == [.5, .5] for s in snapshots[1:])
    assert len(calls) == 2
    first = snapshots[2]['oracle_events'][0]
    assert calls[0][0] == [first['target_id'], snapshots[1]['Q'][1]]
    np.testing.assert_allclose(calls[0][1], [2/3, 1/3])
    assert all(n > 0 for n in first['stats']['opponent_counts'])
    for s in snapshots[2::3]:
        e, = s['oracle_events']
        _, _, T, M, R, _ = store.load_population(tmp_path, e['matrix_version'])
        j = [p.policy_id for p in T].index(e['target_id'])
        L = relative_floor(M, s['anchor'], .025)
        np.testing.assert_allclose(e['floor'], L)
        assert e['F_before'] == pytest.approx(e['eta'] - L @ e['mu'])
        assert e['F_before'] == pytest.approx(np.array(e['x']) @ R[:, j])
        assert e['F_after'] >= e['F_before'] - 1e-8
        assert len(e['mu']) == M.shape[1]
    last = snapshots[-1]
    assert (last['n'], last['m']) == (4, 6)
    P, _, _, M, _, _ = store.load_population(tmp_path)
    options = np.array(last['screening']['options'])
    np.testing.assert_allclose(options[0], padded_anchor(last['anchor'], len(P)))
    assert (options @ M >= relative_floor(M, last['anchor'], .025) - 1e-7).all()
    for entry in last['screening']['candidates']:
        assert len(entry['audit']['columns']) == 6
    pop.train_population(*args)
    assert len(calls) == 2


def test_relative_rival_sign_and_sampling(monkeypatch):
    from dace import ppo
    def inspect(game, pool, probs, player, steps, seed, cfg, name, own, **kwargs):
        assert pool == ['a', 'b', 'a', 'b'] and player == 1
        values = np.array([.1, .2, .1, .2])
        signed = -values * kwargs['reward_signs']
        assert probs @ signed == pytest.approx((.18-.1)/2)
    monkeypatch.setattr(ppo, '_train', inspect)
    ppo.train_relative_rival(None, ['a', 'b'], [.2, .8], [1., 0.], 1, 1, {}, 'b')


@pytest.mark.parametrize('name', ['kuhn_poker', 'leduc_poker'])
def test_sampled_mixture_against_tree(name):
    from dace.engine import Game, rule_policy
    from dace.poker import PokerSampler
    game = Game(name)
    actors = [rule_policy(game, str(i), i) for i in range(3)]
    weights = [.3, 0., .7]
    rival = rule_policy(game, 'rival', 11)
    expected = sum(w * game.exact_tree.evaluate(a, rival)[0] for w, a in zip(weights, actors))
    sim = PokerSampler(game)
    draws = sim.draw(actors, weights, rival, 12, 50000)
    np.testing.assert_array_equal(draws, sim.draw(actors, weights, rival, 12, 50000))
    assert abs(draws.mean() - expected) < 5 * draws.std() / np.sqrt(len(draws))


def test_rps_orientation_and_dual():
    m = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    c = np.array([-.1, .75, -.65])
    x, y, v = nash(m)
    np.testing.assert_allclose(x, np.full(3, 1 / 3))
    np.testing.assert_allclose(x, y)
    assert v == pytest.approx(0)
    x, value, mu, eta = frontier(m, c, -.3)
    np.testing.assert_allclose(x, [1 / 3, 1 / 3 + .3, 1 / 3 - .3])
    assert value == pytest.approx(.42)
    assert value == pytest.approx(eta + .3 * mu.sum())
    np.testing.assert_allclose(mu * (x @ m + .3), 0, atol=1e-9)
    with pytest.raises(InfeasibleFrontier):
        frontier(m, c, .01)


def test_rectangular_zero_sum_and_free_negative_value():
    m = np.array([[-1, -4, -3], [-4, -1, -3]])
    x, y, v = nash(m)
    assert v == pytest.approx(-3)
    assert np.min(x @ m) == pytest.approx(v)
    assert np.max(m @ y) == pytest.approx(v)
    assert nash(-m.T)[2] == pytest.approx(-v)


def test_fixed_set_row_gain_and_budget_monotonicity():
    m = 1.7 * np.eye(3) - .8
    for row, expected in [(None, -.1), ([.85, -.7, -.7], -.03), ([.6, .1, .1], .7333333333)]:
        if row is not None:
            m = np.vstack([m, row])
        assert frontier(m, m[:, 0], -.3)[1] == pytest.approx(expected)
        assert frontier(m, m[:, 0], -.4)[1] >= expected - 1e-8
    repeated = np.vstack([m, m[0]])
    assert frontier(repeated, repeated[:, 0], -.3)[1] == pytest.approx(expected)


def test_scheduler_stratification_decay_and_restore():
    scheduler = TaskScheduler(8, 7, 4)
    selected = []
    for _ in range(4):
        i = scheduler.select()
        scheduler.update(i, 1., .02)
        selected.append(i)
    assert len(set(i // 7 for i in selected)) == 4
    assert len(set(i % 7 for i in selected)) == 4
    previous = scheduler.d.copy()
    scheduler.new_risk()
    np.testing.assert_allclose(scheduler.d, previous / 2)
    restored = TaskScheduler.from_state(scheduler.state())
    for _ in range(35):
        i = scheduler.select()
        assert i == restored.select()
        if (scheduler.t + 1) % 5 == 0:
            assert scheduler.count[i] == scheduler.count.min()
        for instance in [scheduler, restored]:
            instance.update(i, .01, .06)


def test_sequence_form_value_scale_for_kuhn():
    import pyspiel
    from dace.lp import sequence_game_value
    assert sequence_game_value(pyspiel.load_game("kuhn_poker")) == pytest.approx(-1 / 18)


def test_shared_warm_snapshots_and_resume(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from dace import population as pop

    def save(policy, path):
        path.write_text(json.dumps(vars(policy)))
    def train(game, opponents, probs, player, steps, seed, cfg, policy_id, own_population=None):
        calls.append((policy_id, tuple(p.policy_id for p in opponents)))
        if fail[0] and "risk_b" in policy_id:
            raise KeyboardInterrupt
        return SimpleNamespace(policy_id=policy_id, score=seed % 7 / 10), {"steps": steps}
    calls, fail = [], [True]
    monkeypatch.setattr(store, "save_policy", save)
    monkeypatch.setattr(store, "load_policy", lambda path: SimpleNamespace(**json.loads(path.read_text())))
    monkeypatch.setattr(pop, "uniform_policy", lambda game, id: SimpleNamespace(policy_id=id, score=0.))
    monkeypatch.setattr(pop, "train_br", train)
    monkeypatch.setattr(pop, "payoff", lambda g, a, b, seed, episodes, exact: (a.score-b.score, 0., episodes))
    game = SimpleNamespace(name="toy", game="toy", scale=1.)
    cfg = dict(br_steps=3, warmstart_br_rounds=1, expansion_blocks=1, risk_grid=[0., .2],
               payoff_eval_episodes=4, exact_payoffs=False)
    targets = [SimpleNamespace(policy_id="target", score=.2)]
    run = tmp_path / "dace" / "11"
    with pytest.raises(KeyboardInterrupt):
        pop.train_population(game, cfg, "dace", 11, run, targets)
    snapshots = store.population_checkpoints(run)
    assert [s["stage"] for s in snapshots] == ["init","warm","equilibrium_a","adaptive_a"]
    assert calls[0][1] == (snapshots[0]["Q"][0],)
    assert calls[1][1] == (snapshots[0]["P"][0],)
    fail[0] = False
    calls.clear()
    pop.train_population(game, cfg, "dace", 11, run, targets)
    assert len(calls) == 1
    P, Q, T, M, R, ref = store.load_population(run)
    assert len(P) == 4 and len(Q) == 3 and len(T) == 1
    np.testing.assert_allclose(M, [[p.score-q.score for q in Q] for p in P])
    np.testing.assert_allclose(R[:, 0], [p.score-.2 for p in P])
    assert store.population_checkpoints(run)[-1]["total_br_steps"] == 15
    calls.clear()
    pop.train_population(game, cfg, "dace", 11, run, targets)
    assert not calls
    other = tmp_path / "nash" / "11"
    pop.train_population(game, cfg, "nash", 11, other, targets)
    assert len(calls) == 3
    assert store.load_population(other, 1)[5] == ref
    assert store.population_checkpoints(other)[1]["P"] == snapshots[1]["P"]


def test_oracle_mixture_merges_duplicate_checkpoints():
    from types import SimpleNamespace
    from dace.population import _oracle_mixture
    policies = [SimpleNamespace(policy_id=i) for i in ("target", "alias", "risk", "inactive")]
    registry = {p.policy_id: {"sha256": h} for p,h in zip(policies, ("a", "a", "b", "c"))}
    opponents, probs = _oracle_mixture(policies[0], policies[1:], [2., 1., 0.], registry)
    assert [p.policy_id for p in opponents] == ["target", "risk"]
    np.testing.assert_allclose(probs, [.75, .25])


def test_frontier_solver_random_feasible_duals():
    rng = np.random.default_rng(12)
    for shape in [(3, 7), (6, 2), (4, 1), (1, 5)]:
        m = rng.uniform(-1, 1, shape)
        c = rng.uniform(-1, 1, shape[0])
        _, _, v = nash(m)
        for floor in [v, v-.2]:
            x, value, mu, eta = frontier(m, c, floor)
            assert np.min(x @ m) >= floor-1e-7
            assert np.min(mu) >= 0.
            assert eta - floor*mu.sum() == pytest.approx(value)
            assert np.max(c + m @ mu) == pytest.approx(eta)


def test_standard_psro_trains_paired_responses_with_equal_total_budget(tmp_path):
    from dace.engine import Game, uniform_policy
    from dace.experiment import require_final
    from dace.checkpoints import population_checkpoints
    from dace.population import train_population

    game = Game("kuhn_poker")
    cfg = dict(method="nash_standard", device="cpu", br_steps=8,
               warmstart_br_rounds=1, expansion_blocks=1, risk_grid=[0., .1],
               payoff_eval_episodes=4, exact_payoffs=True,
               ppo=dict(rollout=8, minibatch=4, epochs=1, num_envs=1))
    run = tmp_path / "nash_standard" / "11"
    targets = [uniform_policy(game, "test_target")]
    P, Q, _, M, _, _ = train_population(game, cfg, "nash_standard", 11, run, targets)

    assert M.shape == (4, 4)
    snapshots = population_checkpoints(run)
    assert [s["stage"] for s in snapshots] == ["init", "warm", "standard_nash", "standard_nash"]
    for previous, current in zip(snapshots, snapshots[1:]):
        left, right = current["oracle_events"]
        assert left["matrix_version"] == right["matrix_version"] == previous["version"]
        assert left["opponents"] == previous["Q"]
        assert right["opponents"] == previous["P"]
        assert left["stats"]["actual_steps"] == right["stats"]["actual_steps"]
    assert require_final(run, cfg)["total_br_steps"] == 40
    again = train_population(game, cfg, "nash_standard", 11, run, targets)
    np.testing.assert_array_equal(again[3], M)
