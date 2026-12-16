from pathlib import Path
import numpy as np
import pytest

from dace.experiment import config, stream, locked_config
from dace.deployment import deployment_modes
from dace.evaluation import independent_frontier, summarize, intervals
import pandas as pd


def test_defaults_and_small_run_use_separate_results(tmp_path):
    production = config('configs/leduc.yaml')
    smoke = config('configs/kuhn_smoke.yaml')
    assert production['device'] == 'cuda:0'
    assert production['output_root'] != smoke['output_root']
    assert len(production['risk_grid']) == 7
    assert stream(11, 'train', 1) != stream(11, 'eval', 1)
    locked_config(tmp_path, production)
    locked_config(tmp_path, production)
    with pytest.raises(ValueError):
        locked_config(tmp_path, smoke)
    assert 'lp' in deployment_modes('nash') and 'exp3' in deployment_modes('nash')


def test_infeasible_common_floor_is_retained():
    rows = independent_frontier(np.array([[-0.2]]), np.array([[0.5]]), 0., [0, .3])
    assert not rows[0]['feasible'] and np.isnan(rows[0]['oracle_return'])
    assert rows[0]['shortfall'] == pytest.approx(.2)
    assert rows[1]['oracle_return'] == pytest.approx(.5)


def test_aggregation_uses_matches_and_seeds():
    rows = [dict(method='dace', mode='lp', epsilon=0., horizon=4, opponent='a',
                 match=m, episode=e, reward=float(m), since_switch=-1,
                 seed=11, regret=0.) for e in range(1,5) for m in range(2)]
    out = summarize(pd.DataFrame(rows))
    assert out.iloc[0]['mean_return'] == .5
    assert out.iloc[0]['cumulative_return'] == 2.
    frame = pd.DataFrame([dict(method='dace',seed=s,mean_return=v)
                          for s,v in [(11,1.),(22,3.)]])
    ci = intervals(frame,['method'],'mean_return').iloc[0]
    assert ci['mean'] == 2. and ci['n_seeds'] == 2


def test_downstream_stages_reject_unfinished_populations(tmp_path):
    import json
    from dace.experiment import require_final
    (tmp_path/'checkpoints').mkdir()
    checkpoint = tmp_path/'checkpoints'/'0003.json'
    checkpoint.write_text(json.dumps(dict(stage='adaptive_a',block=0,version=3)))
    cfg = dict(method='dace',warmstart_br_rounds=1,expansion_blocks=1)
    with pytest.raises(ValueError,match='unfinished'):
        require_final(tmp_path,cfg)
    (tmp_path/'checkpoints'/'0004.json').write_text(json.dumps(dict(stage='risk_b',block=0,version=4)))
    assert require_final(tmp_path,cfg)['version'] == 4


def test_matched_test_uses_disjoint_training_lineages():
    from dace.evaluation import verify_splits
    from types import SimpleNamespace
    with pytest.raises(ValueError,match='lineage'):
        verify_splits({'validation':[{'identity':'validation-v1','lineage':'a'}]},
                      [SimpleNamespace(identity='test-v1',lineage='a')])


def test_seed_summary_has_equal_opponent_and_seed_weights():
    # One seed has twice as many completed replicas as the other seed.
    samples = pd.DataFrame([('dace',11,0.),('dace',11,0.),('dace',22,1.)],
                           columns=['method','seed','reward'])
    result = intervals(samples,['method'],'reward').iloc[0]
    assert result['mean'] == .5 and result['n_seeds'] == 2


def test_evaluation_conditional_policy_law_does_not_resolve_next_switch():
    from dace.opponents import switching
    from types import SimpleNamespace
    p,q = (SimpleNamespace(policy_id=n) for n in ('first','second'))
    state = switching(p,q,'haz','t','hazard').start(7)
    state.update(None,0.)
    assert state.next_policy_distribution() == [(p,.9),(q,.1)]
    assert state.pending_hazard
    state.policy
    assert len(state.next_policy_distribution()) == 1


def test_dqn_batch_probabilities_match_single_state_and_legal_mask():
    import torch
    from types import SimpleNamespace
    from dace.banks import QPolicy
    torch.manual_seed(0)
    agent = QPolicy(SimpleNamespace(obs_dim=3,n_actions=3),'dqn','cpu')
    obs = np.array([[0,0,1],[1,2,3]],dtype=np.float32)
    mask = np.array([[True,False,False],[True,False,True]])
    probs = agent.batch_probs(obs,mask)
    np.testing.assert_allclose(probs,np.stack([agent.probs(o,m) for o,m in zip(obs,mask)]))
    assert np.all(probs[~mask] == 0) and np.allclose(probs.sum(1),1.)
