"""Re-score complete relative-PPO cohorts without selecting on exact payoffs."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from dace.controlled import STYLES, BettingRule, frozen_seat
from dace.engine import Game, load_policy, rule_policy, uniform_policy
from dace.experiment import config
from scripts.evaluate_relative import ROOT, OUT as PREV, SEEDS, load, read
from scripts.train_candidates import ActorPolicy, audited_worst

OUT = PREV.parent / 'ablation'
SIGMA = .025
TOL = 1e-8


def target(game, seed, name):
    if name == 'target-uniform':
        return uniform_policy(game, name)
    if name.endswith('-rule'):
        return rule_policy(game, name, int(name.split('-')[1]))
    path, = (ROOT.parent / '_banks' / str(seed)).glob('*/target/' + name + '.pt')
    return load_policy(path)


def collect(game, fixed, seed):
    run = ROOT / str(seed)
    cfg = config(run / 'config_resolved.yaml')
    assert cfg['relative']['sigma'] == SIGMA
    p, f = read(seed, 'population'), read(seed, 'frozen')
    assert p['completed_blocks'] == len(p['blocks']) == cfg['expansion_blocks'] == 51
    assert len(p['risks']) == 107
    check = pd.read_csv(PREV / f'audit_{seed}.csv').set_index('block')
    base = load(seed, p['base'])
    names = [b['actor'] for b in p['blocks']]
    actors = base + load(seed, names)
    wrapped = [ActorPolicy(game, a) for a in actors]
    anchor = np.asarray(p['anchor'])
    n = len(base)
    w0 = audited_worst(game, wrapped[:n], anchor)
    assert f['actors'][:n] == p['base']
    targets = [target(game, seed, k) for k in p['targets']]
    assert [x.policy_id for x in targets] == p['targets']
    values = np.array([[game.exact_tree.evaluate(a,b)[0] for b in fixed + targets] for a in actors])
    ref = anchor @ values[:n]
    keep = [x['actor'] for x in f['audit'] if x['passed']]
    assert keep == f['actors'][n:]
    assert [x['actor'] for x in f['audit']] == [b['actor'] for b in p['blocks'] if b['accepted']]
    snapshots = [np.load(PREV/f'{seed}_{k}.npz')['values'][:,0] for k in STYLES]
    np.testing.assert_allclose(ref[:4],[v[0] for v in snapshots],atol=TOL,rtol=0)
    rows = []
    for i, b in enumerate(p['blocks']):
        coef = b['share']
        assert 0 < coef <= 1 and b['block'] == i
        original = json.loads((run/'blocks'/f'{i:04d}.json').read_text())
        assert all(original[k] == b[k] for k in b)
        raw = audited_worst(game,[wrapped[n+i]],np.array([1.]))
        mix = raw if coef == 1 else audited_worst(game, wrapped[:n]+[wrapped[n+i]],
                                                  np.r_[anchor * (1-coef),coef])
        pair = check.loc[i]
        assert pair.actor == b['actor'] and pair.kept == (b['actor'] in keep)
        err = max(abs(w0-pair.baseline_w),abs(w0-raw-pair.raw_increase),abs(w0-mix-pair.increase))
        assert err < TOL, (seed,i,err)
        assert w0-mix <= coef*(w0-raw)+TOL
        raw_gain = values[n+i] - ref
        mixed_gain = coef * raw_gain
        j = p['targets'].index(b['target'])+4
        kept = b['actor'] in keep
        if kept:
            idx = keep.index(b['actor'])+1
            np.testing.assert_allclose(ref[:4]+mixed_gain[:4], [v[idx] for v in snapshots],rtol=0,atol=TOL)
            np.testing.assert_allclose(f['options'][idx][idx+n-1], coef)
        rows.append(dict(seed=seed, **b, kept=kept, w0=w0, raw_w=raw, mix_w=mix,
                         raw_risk=w0-raw, mix_risk=w0-mix, lp_error=err,
                         raw_pool_loss=pair.pool_loss/coef, mix_pool_loss=pair.pool_loss,
                         raw_full_loss=pair.full_loss/coef, mix_full_loss=pair.full_loss,
                         base_fixed=ref[:4].mean(),raw_gain=raw_gain[:4].mean(),mix_gain=mixed_gain[:4].mean(),
                         raw_target=raw_gain[j],mix_target=mixed_gain[j],
                         **{'raw_'+s:raw_gain[k] for k,s in enumerate(STYLES)},
                         **{'mix_'+s:mixed_gain[k] for k,s in enumerate(STYLES)}))
        if i % 10 == 0:
            print(seed,i,flush=True)
    return pd.DataFrame(rows)


def late_risks(game, data):
    """Replay the initial and final risk sets for failures against the final bank."""
    rows = []
    for seed, sub in data[data.mix_pool_loss > SIGMA + TOL].groupby('seed'):
        p = read(int(seed), 'population')
        rivals = load(int(seed), p['risks'])
        own = load(int(seed), p['base'] + sub.actor.tolist())
        mat = np.array([[game.exact_tree.evaluate(a, b)[0] for b in rivals] for a in own])
        ref = p['anchor'] @ mat[:5]
        for value, row in zip(mat[5:], sub.itertuples(), strict=True):
            d = (ref - value) * row.share
            block = ROOT/str(seed)/'blocks'/f'{row.block:04d}.json'
            initial = json.loads(block.read_text())['risks']
            n = len(initial)
            assert p['risks'][:n] == initial
            j = d.argmax()
            np.testing.assert_allclose(d.max(), row.mix_pool_loss, atol=TOL, rtol=0)
            rows.append(dict(seed=seed, block=row.block, initial_pool=n, loss_at_admission=d[:n].max(),
                             loss_at_freeze=d.max(), worst=p['risks'][j], reference=ref[j],
                             option_return=ref[j]-d[j]))
    pd.DataFrame(rows).to_csv(OUT/'late_risks.csv', index=False)


def summarize(stage, d, prefix):
    risk = d[prefix+'_risk']
    gain = d[prefix+'_gain']
    return dict(stage=stage, n=len(d), n_mixed=0 if prefix=='raw' else int((d.share<1).sum()),
                violations=int((risk>SIGMA+TOL).sum()), max_risk=risk.max(), mean_risk=risk.mean(),
                p95_risk=risk.quantile(.95), gains=gain.mean(), target=d[prefix+'_target'].mean(),
                pool_violations=int((d[prefix+'_pool_loss']>SIGMA+TOL).sum()),
                max_pool_loss=d[prefix+'_pool_loss'].max(), positive=int((gain>0).sum()),
                improved=int(((risk<=TOL)&(gain>0)).sum()),
                **{s:d[prefix+'_'+s].mean() for s in STYLES})


def report(data):
    summary = []
    for seed, g in [('all',data), *data.groupby('seed')]:
        for name, sub, pre in [('raw',g,'raw'),('calibrated',g,'mix'),
                               ('admission',g[g.accepted],'mix'),('final',g[g.kept],'mix'),
                               ('kept_raw',g[g.kept],'raw'),('removed',g[~g.kept],'mix')]:
            summary.append(dict(seed=seed, **summarize(name,sub,pre)))
    tab = pd.DataFrame(summary)
    tab.to_csv(OUT/'stages.csv',index=False)
    print(tab.head(6).to_string(index=False))


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    g = Game('leduc_poker')
    opponents = [frozen_seat(g,BettingRule(g,s),1,s) for s in STYLES]
    for s in SEEDS:
        collect(g,opponents,s).to_csv(OUT/f'pairs_{s}.csv',index=False)
    data = pd.concat([pd.read_csv(OUT/f'pairs_{s}.csv') for s in SEEDS],ignore_index=True)
    data.to_csv(OUT/'pairs.csv',index=False)
    late_risks(g, data)
    report(data)
