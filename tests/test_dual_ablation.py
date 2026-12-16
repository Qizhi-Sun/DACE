import json

import numpy as np
import pytest

from dace.engine import Game, rule_policy, uniform_policy
from dace.experiment import config
from dace.sampled_poker import PokerSampler
from scripts.report_dual_ablation import collect, differences
from scripts.train_candidates import ActorPolicy, audited_worst
from scripts.train_dual_ablation import ARMS, Audit, FixedBank, run_one


def test_only_dual_uses_measured_drops(monkeypatch):
    cfg = config('configs/leduc_dual_ablation.yaml')
    expected = {'target': [1, 0, 0], 'fixed': [.5, .25, .25], 'dual': [.5, .5, 0]}
    for arm in ARMS:
        exp = FixedBank(None, [], None, ['b0', 'b1'], 't', cfg, 11, 0, arm=arm)
        np.testing.assert_allclose(exp.distribution()[1], [1, 0, 0])
        monkeypatch.setattr(exp, 'assess', lambda *args: np.array([[0, 0, .15], [0, 0, -.05]]))
        opponents, weights = exp.update(None, cfg['br_steps'])
        assert opponents == ['t', 'b0', 'b1']
        np.testing.assert_allclose(weights, expected[arm])
        assert not exp.searches


def test_complete_triples_only_and_resume(tmp_path):
    cfg = config('configs/leduc_relative_smoke.yaml')
    cfg.update(fixed_risk_mass=.5, expansion_blocks=1)
    game = Game('kuhn_poker')
    sim = PokerSampler(game)
    base = [uniform_policy(game, 'anchor')]
    data = (base, np.ones(1), [rule_policy(game, 'b', 23)], [rule_policy(game, 't', 42)])
    audit = Audit(game, *data)
    for arm in ARMS:
        assert collect(tmp_path, cfg).empty
        row = run_one(cfg, 11, 0, arm, tmp_path, sim, data, audit)
        hands = sim.episodes
        again = run_one(cfg, 11, 0, arm, tmp_path, sim, data, audit)
        assert hands == sim.episodes and row['sha256'] == again['sha256']
    d = collect(tmp_path, cfg)
    assert len(d) == 3 and d.sampled_hands.nunique() == 1
    assert d[d.arm == 'target'].risk_share.item() == 0.
    diff = differences(d)
    assert diff.iloc[0].raw_gain == pytest.approx(row['raw_gain']-d.iloc[0].raw_gain)
    path = tmp_path/'11'/'dual'/'0000.json'
    path.write_text(json.dumps(dict(row, sampled_hands=0)))
    with pytest.raises(ValueError, match='Unmatched sampled_hands'):
        collect(tmp_path, cfg)


def test_risk_matches_independent_best_response():
    game = Game('kuhn_poker')
    a, b, c, t = [rule_policy(game, str(i), i) for i in range(4)]
    audit = Audit(game, [a], np.ones(1), [b], [t])
    result = audit.score(c, .35, 0)
    wrapped = [ActorPolicy(game, p) for p in [a, c]]
    def worst(x):
        return audited_worst(game, wrapped, np.array([1.-x, x]))
    assert result['raw_risk'] == pytest.approx(worst(0)-worst(1), abs=1e-7)
    assert result['mix_risk'] == pytest.approx(worst(0)-worst(.35), abs=1e-7)
