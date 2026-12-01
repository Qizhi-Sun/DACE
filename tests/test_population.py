import numpy as np
import pytest

from dace.lp import InfeasibleFrontier, frontier, nash
from dace.scheduler import TaskScheduler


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
    monkeypatch.setattr(pop, "save_policy", save)
    monkeypatch.setattr(pop, "load_policy", lambda path: SimpleNamespace(**json.loads(path.read_text())))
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
    snapshots = pop.population_checkpoints(run)
    assert [s["stage"] for s in snapshots] == ["init","warm","equilibrium_a","adaptive_a"]
    assert calls[0][1] == (snapshots[0]["Q"][0],)
    assert calls[1][1] == (snapshots[0]["P"][0],)
    fail[0] = False
    calls.clear()
    pop.train_population(game, cfg, "dace", 11, run, targets)
    assert len(calls) == 1
    P, Q, T, M, R, ref = pop.load_population(run)
    assert len(P) == 4 and len(Q) == 3 and len(T) == 1
    np.testing.assert_allclose(M, [[p.score-q.score for q in Q] for p in P])
    np.testing.assert_allclose(R[:, 0], [p.score-.2 for p in P])
    assert pop.population_checkpoints(run)[-1]["total_br_steps"] == 15
    calls.clear()
    pop.train_population(game, cfg, "dace", 11, run, targets)
    assert not calls
    other = tmp_path / "nash" / "11"
    pop.train_population(game, cfg, "nash", 11, other, targets)
    assert len(calls) == 3
    assert pop.load_population(other, 1)[5] == ref
    assert pop.population_checkpoints(other)[1]["P"] == snapshots[1]["P"]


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
    from dace.population import population_checkpoints, train_population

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
