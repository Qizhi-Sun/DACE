from types import SimpleNamespace

import numpy as np
import pytest

from dace import risk
from dace.experiment import json_file, stream
from dace.lp import relative_floor
from experiments.coverage import train_arm
from experiments.scale import Trial, cycle_order


def test_shared_audit_and_cut_counts(tmp_path):
    trial = object.__new__(Trial)
    trial.root = tmp_path
    trial.initial = np.zeros((2, 1))
    trial.sigma = .025
    trial.p = np.array([1., 0.])
    trial.R = np.eye(2)
    trial.order = [(0, 0), (1, 1)]
    trial.seed = 11
    trial.init_chain()
    column = [0., -.1]
    expanded = np.column_stack((trial.initial, column))
    records = [dict(kind='initial', decision=d, column=column) for d in (None, 'task', 'task')]
    trial.chains['coverage'] = expanded, records
    trial.measure_cuts('coverage')
    trial.measure_cuts('coverage')
    rows = trial.cuts['coverage']
    assert [r['excluded'] for r in rows] == [0, 1, 0]
    assert rows[1]['mean_excess'] == pytest.approx(.075/2)
    stats = np.array([[0., .1], [0., .01]])
    estimates = [risk.audit_column('test', stats, M, relative_floor(M, trial.p, trial.sigma),
                                   trial.sigma, 65536, .05)['estimate']
                 for M in (trial.initial, expanded)]
    assert estimates == pytest.approx([.1, .025])


def test_cycle_shuffle_and_resume_offset(tmp_path):
    pairs = [(k, k+3) for k in range(17)]
    assert cycle_order(pairs, 11, 0) == pairs
    shuffled = cycle_order(pairs, 11, 1)
    assert sorted(shuffled) == pairs and shuffled == cycle_order(pairs, 11, 1)
    assert shuffled != pairs
    for i in (2, 3):
        json_file(tmp_path/f'call_{i:03}.json',
                  dict(call=i, block=0, name=f's11.original.{i}', advance=i == 3,
                       seed=stream(11, 'fixed-population', i), stats={'actual_steps': 100},
                       state={'next': None}, decision='unconditional', column=[0., -.1]))
    args = SimpleNamespace(steps=100)
    inputs = (tmp_path, 'original', args, None, None, {'risk_grid': [.025]}, 11,
              [], np.array([1., 0.]), np.zeros((2, 1)), np.eye(2), [(0, 1)])
    M, calls = train_arm(*inputs, offset=2)
    assert M.shape == (2, 3) and [r['call'] for r in calls] == [2, 3]
    args.steps += 1
    with pytest.raises(ValueError, match='Checkpoint mismatch'):
        train_arm(*inputs, offset=2)
