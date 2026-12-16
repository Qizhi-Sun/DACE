"""Independent Leduc evaluation. Does not update the training runs."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from open_spiel.python.algorithms import sequence_form_utils as seq

from dace.controlled import STYLES, BettingRule, frozen_seat
from dace.engine import Game, load_policy, play
from dace.experiment import stream
from dace.relative_agent import RelativeAgent
from scripts.train_candidates import actor_sequences

ROOT = Path('outputs_relative/leduc/relative')
OUT = Path('outputs_relative/results')
SEEDS = [11,22,33]
N, H = 128, 64


def read(seed, name):
    return json.loads((ROOT/str(seed)/(name+'.json')).read_text())


def load(seed, names):
    return [load_policy(ROOT/str(seed)/'policies'/(n+'.pt')) for n in names]


def verify(seed):
    g = Game('leduc_poker')
    p, f, audit = [read(seed, k) for k in ('population','frozen','exact_audit')]
    assert p['completed_blocks']==51 and len(p['risks'])==107
    assert Counter(b['target'] for b in p['blocks']) == Counter(p['targets']*3)
    assert len(list((ROOT/str(seed)/'blocks').glob('*.json')))==51
    assert f['actors'][5:] == [x['actor'] for x in f['audit'] if x['passed']]
    opts = np.array(f['options'])
    np.testing.assert_allclose(opts.sum(1),1)
    np.testing.assert_allclose(opts[0,:5],p['anchor'])
    own = load(seed,p['base']+[b['actor'] for b in p['blocks']])
    rivals = load(seed,p['risks'])
    _, ids, act, parents, payoff, _ = seq.construct_vars(g.game)
    flow = seq.construct_constraint_vars(parents,ids,act)
    other = SEEDS[(SEEDS.index(seed)+1)%3]
    foreign = load(other,read(other,'population')['risks'])
    plans = [actor_sequences(g,i,pool,ids[i],act[i],parents[i],flow[i])
             for i,pool in enumerate((own,rivals+foreign))]
    G = csr_matrix(payoff[0]).T @ plans[0] / g.scale
    ref = G[:,:5] @ p['anchor']
    F, rhs = flow[1]
    F = csr_matrix(F)

    def minimum(c):
        r = linprog(c, A_eq=F, b_eq=rhs, bounds=(0,None),method='highs',
                    options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
        assert r.success
        return r.fun

    w0 = minimum(ref)
    np.testing.assert_allclose(w0,audit['worst'][0],atol=1e-7)
    rows = []
    for i,b in enumerate(p['blocks']):
        c = G[:,5+i]
        share = b['share']
        idx = f['actors'].index(b['actor'])-4 if b['actor'] in f['actors'] else None
        raw_w = minimum(c)
        mix_w = minimum((1-share)*ref + share*c)
        full_drop = -minimum(c-ref)
        local, cross = np.split((ref-c) @ plans[1],2)
        pool_drop = float(local.max())
        near = .9*local[1:] + .1*cross[1:]
        assert full_drop >= pool_drop - 1e-7
        if idx is not None:
            np.testing.assert_allclose(mix_w, audit['worst'][idx], atol=1e-7,rtol=0)
            np.testing.assert_allclose(share,opts[idx,idx+4])
        rows.append(dict(seed=seed, option=idx, kept=idx is not None, baseline_w=w0,
                         recheck_error=abs(mix_w-audit['worst'][idx]) if idx else None,
                         raw_increase=w0-raw_w, increase=w0-mix_w, pool_loss=share*pool_drop,
                         full_loss=share*full_drop, near_loss=share*near.max(),
                         cross_loss=share*cross[1:].max(), near_avg_gain=-share*near.mean(),
                         near_violations=int((share*near>.025+1e-8).sum()),
                         cross_violations=int((share*cross[1:]>.025+1e-8).sum()), **b))
    pd.DataFrame(rows).to_csv(OUT/f'audit_{seed}.csv',index=False)


@torch.inference_mode()
def evaluate(seed):
    game = Game('leduc_poker')
    agent = RelativeAgent(ROOT/str(seed),seed)
    options, actors = agent.options, agent.actors
    risk = np.array(read(seed,'exact_audit')['differences'])
    R = np.array(read(seed,'frozen')['R'])
    static = int(R.mean(1).argmax())
    names = list(STYLES)
    rivals = [frozen_seat(game,BettingRule(game,s),1,s) for s in STYLES]
    # Six checkpoints throughout expansion, including both endpoints.
    other = SEEDS[(SEEDS.index(seed)+1)%3]
    for k in (0,10,20,30,40,50):
        name = read(other,'population')['risks'][6+2*k]
        names.append('cross_'+str(k))
        rivals += load(other,[name])
    games = [(name,i,i) for i,name in enumerate(names)] + [('raise_fold',0,2),('fold_raise',2,0)]
    value = options @ np.array([[game.exact_tree.evaluate(a,b)[0] for b in rivals] for a in actors])
    out = []
    for name, first, second in games:
        rng = np.random.default_rng(stream(seed,'evaluation',name))
        z = [m.initial(N) for m in agent.model]
        choices = []
        for t in range(H):
            j = first if t<16 else second
            scores = torch.stack([m.predict(h) for m,h in zip(agent.model,z)]).mean(0).numpy()
            pick = (scores @ options.T).argmax(1) if t else np.zeros(N,dtype=int)
            if t==0:
                zero_history = int(np.argmax(options @ scores[0]))
            choices.append(pick)
            ret = value[pick,j]
            out.append(dict(seed=seed,case=name,hand=t+1,baseline=value[0,j],adaptive=ret.mean(),
                            gain=ret.mean()-value[0,j],static=value[static,j],static_id=static,
                            history=ret.mean()-value[static,j],zero=value[zero_history if t else 0,j],
                            oracle=value[:,j].max(),max_risk=risk[pick].max(),mean_risk=risk[pick].mean()))
            if t==H-1:
                continue
            ids = (options[pick].cumsum(1) < rng.random((N,1))).sum(1)
            events = []
            for a,draw in zip(ids,rng.integers(2**62,size=N)):
                traj, reward = play(game,actors[a],rivals[j],int(draw))
                events.append((traj,int(a),reward))
            z = [m.match(m.summaries(events)[:,None],h[None])[1][0] for m,h in zip(agent.model,z)]
        np.savez_compressed(OUT/f'{seed}_{name}.npz',choices=choices,values=value[:,[first,second]])
        print(seed,name,'gain',np.mean([x['gain'] for x in out[-H:]]),flush=True)
    pd.DataFrame(out).to_csv(OUT/f'play_{seed}.csv',index=False)


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    for s in SEEDS:
        if 'play' not in sys.argv:
            verify(s)
            print('verified',s,flush=True)
        if 'audit' not in sys.argv:
            evaluate(s)
