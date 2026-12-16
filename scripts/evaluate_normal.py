"""Roll out ordinary deployment policies, then independently audit their chosen mixtures."""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
import torch

from dace.context import load_context, OnlineAgent
from dace.controlled import opponent_suite
from dace.engine import Game, play
from dace.evaluation import as_csv
from dace.experiment import config, file_hash, json_file, lock, require_final, stream
from dace.lp import nash
from dace.offline_candidates import load_candidate_agent
from dace.checkpoints import load_population
from scripts.evaluate_controlled import PAIRED_CASES
from dace.poker import sequence_payoffs, audited_worst, ActorPolicy


def evaluate(run, output, mode, library, risk_bank, matches, horizon):
    cfg = config(run/'config_resolved.yaml')
    snapshot = require_final(run, cfg)
    if cfg['game'] != 'leduc_poker' or cfg['game_params'].get('starting_player', 0) != 0:
        raise ValueError('This experiment uses the first seat of two-player Leduc')
    P,Q,_,M,_,ref = load_population(run, snapshot['version'])
    game = Game(cfg['game'], cfg['game_params'])
    seed = cfg['seed']
    torch.set_num_threads(1)
    x0 = nash(M)[0]
    if mode == 'candidate':
        agent = load_candidate_agent(run, library)
    else:
        bank = M
        if risk_bank is not None:
            with np.load(risk_bank) as data:
                bank = data['M']
                ids = snapshot['P']
                hashes = [snapshot['registry'][key]['sha256'] for key in ids]
                if (data['actor_ids'].tolist() != ids or data['actor_hashes'].tolist() != hashes
                        or data['original_rival_ids'].tolist() != snapshot['Q']
                        or data['seed'].item() != seed or data['source_version'].item() != snapshot['version']
                        or data['epsilon'].item() != .025):
                    raise ValueError('Augmented risk bank belongs to a different frozen run or budget')
            if (bank.ndim != 2 or bank.shape[1] <= M.shape[1] or not np.isfinite(bank).all()
                    or not np.array_equal(bank[:, :M.shape[1]], M)):
                raise ValueError('Augmented risk bank must contain the complete original matrix as its prefix')
        agent = OnlineAgent(P, bank, snapshot['anchor'], .025, load_context(game, P, dict(cfg,device='cpu'),run),
                            'lp', np.random.default_rng(0))
    cases, opponents, _ = opponent_suite(game)
    payoffs = {b.policy_id: np.array([game.exact_tree.evaluate(a,b)[0] for a in P]) for b in opponents}
    scenarios = {case.identity: case for case in cases}
    learned = {}
    # Common, independently trained, frozen opponents across the three evaluated seeds.
    learned_runs = {}
    for method in ('nash_standard', 'selfplay'):
        base = Path('outputs/leduc')/method/'11'
        snap = require_final(base, config(base/'config_resolved.yaml'))
        learned_runs[method] = file_hash(base/'checkpoints'/f'{snap["version"]:04d}.json')
        own, rivals, _, matrix, _, _ = load_population(base, snap['version'])
        policies, probs = (rivals, nash(matrix)[1]) if method == 'nash_standard' else ([own[0]], [1.])
        values = sum(p*np.array([game.exact_tree.evaluate(a,b)[0] for a in P])
                     for b,p in zip(policies, probs) if p > 0)
        learned[method] = policies, probs, values
    settings = dict(seed=seed,run=str(run), mode=mode, matches=matches,horizon=horizon,
                    checkpoint=file_hash(run/'checkpoints'/f'{snapshot["version"]:04d}.json'),
                    context=file_hash(run/'context.pt'), learned=learned_runs,
                    library=file_hash(library) if library else None, risk_bank=file_hash(risk_bank) if risk_bank else None)
    output.mkdir(parents=True,exist_ok=True)
    with lock(output/'.lock'):
        manifest = output/'settings.json'
        if manifest.exists() and settings != json.loads(manifest.read_text()):
            raise ValueError('Output contains a different configuration')
        json_file(manifest,settings)
        for name in [*scenarios,*learned]:
            path = output/f'{name}.parquet'
            if path.exists():
                continue
            items = []
            seed_key = 'controlled-switch-pair' if name in PAIRED_CASES else f'controlled-{name}'
            for match in range(matches):
                key = stream(seed,'test-match',seed_key,horizon,match)
                player = copy(agent)
                player.rng = np.random.default_rng(stream(key,'a'))
                player.reset()
                state = scenarios[name].start(stream(key,'b')) if name in scenarios else None
                rival_rng = np.random.default_rng(stream(key,'b'))
                for episode in range(1,horizon+1):
                    i,x = player.begin_episode()
                    if state is not None:
                        b = state.policy
                        u = payoffs[b.policy_id]
                    else:
                        rivals,probs,u = learned[name]
                        b = rivals[rival_rng.choice(len(rivals),p=probs)]
                    trajectory,reward = play(game,P[i],b,stream(key,'episode',episode))
                    player.end_episode(trajectory,reward)
                    if state is not None:
                        state.update(None,reward)
                    items.append((name,match,episode,reward,x@u,x0@u,x.tolist()))
            data = pd.DataFrame(items,columns=['opponent','match','episode','reward','expected_return','pool_nash','mixture'])
            partial = path.with_suffix('.partial')
            data.to_parquet(partial,index=False)
            partial.replace(path)
            print(name, 'complete',flush=True)
        df = pd.concat([pd.read_parquet(output/f'{name}.parquet') for name in [*scenarios,*learned]],ignore_index=True)
        if len(df) != (len(scenarios)+len(learned))*horizon*matches or df.duplicated(['opponent','match','episode']).any():
            raise ValueError('Incomplete experiment grid')
        # Only the auditor consults the full game. No audit result is fed back to the deployed agent.
        G, (flow,rhs) = sequence_payoffs(game,P,Q,M)
        flow = csr_matrix(flow)
        def worst(x):
            opt = linprog(G@x, A_eq=flow,b_eq=rhs,bounds=(0,None),method='highs',
                          options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            if not opt.success:
                raise ArithmeticError(opt.message)
            return opt.fun
        baseline = worst(x0)
        np.testing.assert_allclose(baseline,audited_worst(game,[ActorPolicy(game,a) for a in P],x0),atol=1e-8,rtol=0)
        xs = np.stack(df.mixture)
        unique, index = np.unique(xs, axis=0, return_inverse=True)
        worsts = np.array([worst(x) for x in unique])
        df['worst_return'] = worsts[index]
        df['exploitability'] = ref-df.worst_return
        df['risk_delta'] = baseline-df.worst_return
        df['restricted_worst'] = (unique@M).min(axis=1)[index]
        df['gain'] = df.expected_return-df.pool_nash
        if mode == 'candidate' and df.risk_delta.max() > agent.extra+1e-8:
            raise ArithmeticError('A deployed candidate failed the independent best-response audit')
        partial = output/'match_returns.partial'
        df.to_parquet(partial,index=False)
        partial.replace(output/'match_returns.parquet')
        summary = df.groupby('opponent').agg(gain=('gain','mean'),expected_return=('expected_return','mean'),
                    realized=('reward','mean'), pool_nash=('pool_nash','mean'),risk=('exploitability','mean'),
                    risk_delta=('risk_delta','mean'), max_delta=('risk_delta','max'),
                    pool_worst=('restricted_worst','mean'),full_worst=('worst_return','mean'))
        summary['baseline_risk'] = ref-baseline
        as_csv(summary.reset_index(), output/'summary.csv')
        print(output/'summary.csv', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['candidate','lp'],required=True)
    p.add_argument('--library',type=Path)
    p.add_argument('--risk-bank',type=Path)
    p.add_argument('--matches',type=int,default=128)
    p.add_argument('--horizon',type=int,default=64)
    a = p.parse_args()
    if (a.mode == 'candidate') != (a.library is not None) or (a.library and a.risk_bank) or min(a.matches,a.horizon)<1:
        p.error('Invalid library, bank, match count or horizon for selected mode')
    evaluate(a.run,a.output,a.mode,a.library,a.risk_bank,a.matches,a.horizon)
