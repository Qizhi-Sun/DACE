import numpy as np
import pytest

from dace.ppo import Episode, conditional_weights
from dace.risk import audit_bank, boundary, confirm


class Coin:
    def __init__(self, p):
        self.p = p

    def batch_probs(self, obs, mask):
        return np.tile([self.p, 1 - self.p], (len(obs), 1))


def test_condition_on_full_hand_and_avoid_underflow():
    actors = [Coin(.6), Coin(.4), Coin(.99)]
    episodes = [Episode(None, 1, 0) for _ in range(4)]
    for ep, actions in zip(episodes, [[0], [0, 1], [0] * 3000, []]):
        ep.opponent_trace = [([0], [1, 1], a) for a in actions]
    actual = conditional_weights(episodes, actors, [1,0,0], [0,1,0])
    np.testing.assert_allclose(actual, [.2,0,1,0], atol=1e-12)
    np.testing.assert_allclose(conditional_weights(episodes, actors, [.5,.5,0], [.5,.5,0]), 0)
    with pytest.raises(ValueError):
        conditional_weights(episodes, [Coin(0)], [1], [1])


def test_probe_separates_old_feasible_set_and_fresh_data():
    class Draws:
        def draw(self, actors, weights, rival, seed, count):
            return np.full(count, np.array(weights) @ actors)

    actors, anchor = [0., -.3], np.array([1., 0.])
    M = np.zeros((2, 1))
    x = boundary(M, anchor, .025, actors)
    np.testing.assert_allclose(x, [0, 1])
    evidence = confirm(Draws(), actors, None, anchor, dict(original=anchor, search=x),
                       2, 10000, .025, .05)
    assert evidence['original']['status'] == 'below'
    assert evidence['search']['status'] == 'violation'
    report, = audit_bank(Draws(), actors, [type('Rival', (), {'policy_id':'b'})()],
                         M, anchor, .025, 10, 10000)
    assert report['status'] == 'violation'
    assert report['estimate'] == pytest.approx(.3)
    updated = boundary(np.c_[M, actors], anchor, .025, actors)
    assert (anchor-updated) @ actors == pytest.approx(.025)


def test_adaptive_search_resume_and_final_budget(tmp_path, monkeypatch):
    from dace import population, checkpoints, risk
    from dace.experiment import config, require_final
    from dace.engine import Game, rule_policy

    cfg = config('configs/leduc_dace_smoke.yaml')
    cfg.update(game='kuhn_poker', method='dace', br_steps=48, expansion_blocks=3,
               relative_reward='conditional', risk_search=dict(checks=64, error=.05))
    game = Game(cfg['game'])
    targets = [rule_policy(game, f't{i}', i) for i in range(2)]
    args = game, cfg, 'dace', 11, tmp_path, targets
    original = risk.probe
    calls = []

    def interrupt(*args):
        if len(calls) == 1:
            raise KeyboardInterrupt
        result = original(*args)
        calls.append(result)
        return result

    def forbidden(*args):
        raise AssertionError("unexpected exact solver")

    monkeypatch.setattr(population, '_exact_reference', forbidden)
    monkeypatch.setattr(risk, 'probe', interrupt)
    with pytest.raises(KeyboardInterrupt):
        population.train_population(*args)
    saved = checkpoints.latest(tmp_path)
    assert saved['search']['next']['kind'] == 'boundary'
    assert saved['oracle_events'][0]['admitted'] is None
    with pytest.raises(ValueError):
        require_final(tmp_path, cfg)
    monkeypatch.setattr(risk, 'probe', original)
    population.train_population(*args)
    last = require_final(tmp_path, cfg)
    assert last['version'] == 10 and last['total_br_steps'] == 11*48
    assert last['search']['next'] is None and last['m'] == 2
    snaps = checkpoints.population_checkpoints(tmp_path)
    probes = [s for s in snaps if s['stage'] == 'risk_b']
    assert len(probes) == 6
    for s in probes:
        e, = s['oracle_events']
        with np.load(tmp_path/s['matrices']) as data:
            assert ((np.array(e['anchor'])-e['challenged']) @ data['M']).max() < .0250001
    population.train_population(*args)
    assert checkpoints.latest(tmp_path) == last


def test_confirmed_separation_preserves_draws_and_needs_reoptimization():
    from dace import checkpoints, risk
    p, x = np.eye(2)
    m = np.array([0., -.3])
    e = {'task': {'status':'violation'}, 'boundary': {'status':'below'}}
    sample = risk.Probe(m, np.array([.1,.1]), np.array([21,22], dtype=np.uint32), x, e)
    assert risk.decide(sample, p, x, .025) == 'task'
    state = risk.next_challenge(risk.cycle_budget(0, 2, 2), 0, 0, np.eye(2), sample, 'task', 1)
    assert state['next']['kind'] == 'repeat' and state['repeat'] == 0
    tables = dict(M=np.zeros((2,1)), M_var=np.zeros((2,1)), M_count=np.ones((2,1),int),
                  M_seed=np.zeros((2,1),np.uint32), Q_ids=np.array(['b']), Q_hashes=np.array(['h']))
    checkpoints.append_column(tables, {'long-name': {'sha256':'s'}}, 'long-name', sample, 200)
    assert tables['Q_ids'].tolist() == ['b','long-name']
    np.testing.assert_array_equal(tables['M_seed'][:,1], sample.seeds)
    assert np.all(tables['M_count'][:,1] == 200)
    assert (p-x) @ tables['M'][:,1] > .025


def test_admission_changes_the_next_lp_and_preserves_new_column(tmp_path, monkeypatch):
    from dace import population, checkpoints, risk
    from dace.experiment import config
    from dace.engine import Game, rule_policy

    cfg = config('configs/leduc_dace_smoke.yaml')
    cfg.update(game='kuhn_poker', br_steps=48, expansion_blocks=2,
               relative_reward='conditional', risk_search=dict(checks=64, error=.05))
    game = Game(cfg['game'])
    targets = [rule_policy(game, f't{i}', i) for i in range(2)]
    update = population._update_tables

    def fixed_objective(*args):
        tables, count = update(*args)
        tables['R'][:] = 0.
        if len(tables['M']) >= 3:
            tables['R'][2, :] = 1.
            tables['M'][:, :2] = 0.
        return tables, count

    monkeypatch.setattr(population, '_update_tables', fixed_objective)
    original = risk.probe
    seen = []

    def first_column(sampler, actors, rival, p, mix, *args):
        seen.append(mix)
        if len(seen) != 1:
            return original(sampler, actors, rival, p, mix, *args)
        return risk.Probe(np.array([0., 0., -.25]), np.zeros(3), np.arange(3, dtype=np.uint32),
                          mix, dict(task=dict(status='violation'), boundary=dict(status='violation')))

    monkeypatch.setattr(risk, 'probe', first_column)
    P, Q, _, M, _, _ = population.train_population(game, cfg, 'dace', 11, tmp_path, targets)
    assert seen[0][2] == pytest.approx(1.)
    assert seen[1][2] == pytest.approx(.1)
    assert len(P) == 4 and len(Q) == 3
    np.testing.assert_array_equal(M[:3, 2], [0., 0., -.25])
    _, restored = checkpoints.deployment_inputs(tmp_path, checkpoints.latest(tmp_path))
    np.testing.assert_array_equal(M, restored)
