"""Comparable frontiers, independent match evaluation and seed-level statistics."""
from copy import copy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from dace.experiment import deployment_modes, json_file, stream, require_final
from dace.lp import InfeasibleFrontier, frontier, nash, relative_floor


def independent_frontier(M, R, ref, budgets, audit_matrix=None):
    # Allow a uniform external benchmark or one reference return per evaluation column.
    security = nash(M - np.asarray(ref))[2]
    rows = []
    for k,c in enumerate(R.T):
        for eps in budgets:
            floor = ref-eps
            row = dict(target=k,epsilon=eps,floor=np.asarray(floor).tolist(),shortfall=max(0.,-eps-security),
                       feasible=False,oracle_return=np.nan,common_worst=np.nan,independent_worst=np.nan)
            try:
                x,value,_,_ = frontier(M,c,floor)
            except InfeasibleFrontier:
                rows.append(row)
                continue
            row.update(feasible=True,oracle_return=value,common_worst=float(min(x@M)))
            if audit_matrix is not None:
                row['independent_worst'] = float(min(x@audit_matrix))
            rows.append(row)
    return rows


def summarize(frame):
    group = ['method','mode','epsilon','horizon','seed','opponent']
    # One observation per match for cumulative return.
    result = frame.groupby(group+['match']).reward.sum().groupby(group).mean().rename('cumulative_return').to_frame()
    result['mean_return'] = frame.groupby(group).reward.mean()
    result['regret'] = frame.groupby(group).regret.mean()
    for n in (4,8,16):
        result[f'first_{n}'] = frame[frame.episode <= n].groupby(group).reward.mean()
    for n in (1,4,8):
        post = frame[frame.since_switch.between(0,n-1)]
        result[f'post_switch_{n}'] = post.groupby(group).reward.mean()
    if 'independent_worst' in frame:
        result['independent_worst'] = frame.groupby(group).independent_worst.mean()
    return result.reset_index()


def intervals(data, groups, metric):
    per_seed = data.groupby(groups+['seed'],as_index=False)[metric].mean()
    out = per_seed.groupby(groups)[metric].agg(mean='mean', n_seeds='count', sem='sem').reset_index()
    width = out['sem'] * t.ppf(.975,out.n_seeds-1)
    return out.assign(low=out['mean']-width,high=out['mean']+width).drop(columns='sem')


def as_csv(frame,path):
    tmp = path.with_suffix('.partial')
    frame.to_csv(tmp,index=False)
    os.replace(tmp,path)


def static_poker(game,P,Q,M):
    from open_spiel.python.algorithms import policy_aggregator, exploitability, expected_game_score
    from open_spiel.python import policy as osp
    class Wrapped(osp.Policy):
        def __init__(self, p, role):
            super().__init__(game.game,[role])
            self.p = p
            self.cache = {}

        def action_probabilities(self,state,player_id=None):
            role = state.current_player() if player_id is None else player_id
            key = state.information_state_string(role)
            if key not in self.cache:
                obs,mask = game.inputs(state,role)
                probs = self.p.probs(obs,mask)
                self.cache[key] = {a:float(probs[a]) for a in state.legal_actions(role)}
            return self.cache[key]

    x,y,_ = nash(M)
    players = [[Wrapped(p,role) for p in pool] for role,pool in enumerate([P,Q])]
    joint = policy_aggregator.PolicyAggregator(game.game).aggregate([0,1],players,[x,y])
    exact = expected_game_score.policy_value(game.game.new_initial_state(), [joint,joint])[0]/game.scale
    from dace.engine import payoff
    mixed = sum(x[i]*y[j]*payoff(game,P[i],Q[j],0,1,exact=True)[0]
                for i in np.flatnonzero(x) for j in np.flatnonzero(y))
    if not np.isclose(exact,mixed,atol=1e-6):
        raise ArithmeticError('Aggregated policy differs from episode-level mixture')
    result = exploitability.nash_conv(game.game,joint,return_only_nash_conv=False)
    b_improvement = float(result.player_improvements[1]/game.scale)
    return dict(exact_profile_return=exact,nash_conv=float(result.nash_conv/game.scale),
                worst_response_return=exact-b_improvement,b_deviation_gain=b_improvement)


class PayoffCache:
    def __init__(self,game,cfg,seed,run):
        self.game,self.cfg,self.seed = game,cfg,seed
        self.path = run/'evaluation_payoffs.json'
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}

    def matrix(self,P,bank):
        from dace.engine import payoff
        matrix = np.empty((len(P),len(bank)))
        for i,a in enumerate(P):
            for j,b in enumerate(bank):
                key = json.dumps([a.policy_id,b.policy_id])
                if key not in self.cache:
                    seed = stream(self.seed,'evaluation-payoff',a.policy_id,b.policy_id)
                    mean,var,count = payoff(self.game,a,b,seed,self.cfg['audit_eval_episodes'],
                                            exact=self.cfg['exact_payoffs'])
                    self.cache[key] = dict(mean=mean,var=var,count=int(count),seed=seed)
                matrix[i,j] = self.cache[key]['mean']
        return matrix

    def save(self):
        json_file(self.path,self.cache)


def frontiers(game,run,cfg,cache,risks,targets,holdout):
    from dace.checkpoints import load_population,population_checkpoints
    rows,stats = [],[]
    previous = {}
    for snap in population_checkpoints(run):
        version = snap['version']
        P,Q,_,M,_,ref = load_population(run,version)
        risk,target,test = [cache.matrix(P,pool) for pool in (risks,targets,holdout)]
        baseline = relative_floor(risk, snap['anchor'], 0.)
        values = independent_frontier(risk,target,baseline,cfg['risk_grid'],test)
        for row in values:
            key = (row['target'],row['epsilon'])
            value = row['oracle_return']
            row['gain'] = value-previous.get(key,np.nan)
            previous[key] = value
            row.update(version=version,stage=snap['stage'],population_size=len(P),
                       target_id=targets[row['target']].policy_id)
            rows.append(row)
        observed = pd.DataFrame(values)
        feasible = observed.feasible.all()
        stat = dict(version=version,stage=snap['stage'],population_size=len(P),risk_size=len(Q),
                    feasible_fraction=observed.feasible.mean(),
                    grid_average=observed.oracle_return.mean() if feasible else np.nan,
                    marginal_contribution=observed.gain.mean() if observed.gain.notna().all() else np.nan)
        if game.name in ('kuhn_poker','leduc_poker'):
            stat.update(static_poker(game,P,Q,M))
            stat['unilateral_exploitability'] = max(0.,ref-stat['worst_response_return'])
        else:
            from dace.static_audit import static_sampled
            stat.update(static_sampled(game,P,Q,M,ref,cfg,cfg['seed'],run,version))
        stats.append(stat)
        cache.save()
    as_csv(pd.DataFrame(rows),run/'frontier.csv')
    as_csv(pd.DataFrame(stats),run/'static.csv')


def combinations(cfg):
    for mode in deployment_modes(cfg['method']):
        for eps in cfg['risk_grid'] if mode in ('lp','interpolation','no_history','random_context') else [0.]:
            for horizon in cfg['match_horizon']:
                yield mode,eps,horizon


def factory(P, M, snapshot, model, mode, eps):
    from dace.context import OnlineAgent
    options = None
    if 'screening' in snapshot and mode in ('lp', 'no_history', 'random_context'):
        if eps != snapshot['screening']['sigma']:
            raise ValueError('Frozen options were audited at another risk budget')
        options = snapshot['screening']['options']
    baseline = snapshot['anchor'] if mode != 'nash' or 'screening' in snapshot else snapshot['x_ne']
    initial = OnlineAgent(P, M, baseline, eps, model, mode, np.random.default_rng(0),
                          options=options)
    def make(seed):
        agent = copy(initial)
        agent.rng = np.random.default_rng(seed)
        agent.reset()
        return agent
    return make


def audit_frozen_options(game, actors, snapshot, run):
    """Evaluate single-hand risk after freezing. Never modify the screened library."""
    from dace.poker import ActorPolicy, audited_worst
    screening = snapshot['screening']
    options = np.asarray(screening['options'])
    wrapped = [ActorPolicy(game, a) for a in actors]
    worst = np.array([audited_worst(game, wrapped, x) for x in options])
    increase = worst[0] - worst
    json_file(run/'exact_audit.json', dict(worst=worst.tolist(), differences=increase.tolist(),
              max_increase=float(increase.max()), sigma=screening['sigma'],
              violations=int((increase > screening['sigma'] + 1e-8).sum())))


def eval_matches(game,P,opponents,lookup,risk,test_risk,ref,cfg,mode,eps,horizon,make,match_seed_key=None):
    from dace.engine import play
    oracle_values = {}
    for opponent in opponents:
        rows = []
        for index in range(cfg['test_matches']):
            seed_key = opponent.identity if match_seed_key is None else match_seed_key
            seed = stream(cfg['seed'],'test-match',seed_key,horizon,index)
            state = opponent.start(stream(seed,'b'))
            agent = make(stream(seed,'a'))
            last,change = None,None
            for episode in range(1,horizon+1):
                i,x = agent.begin_episode()
                # Private evaluation labels are computed only after the choice.
                # The oracle and payoff of x condition on the same offline prefix.
                probs = {p.policy_id: w for p,w in state.next_policy_distribution()}
                c = sum(v*lookup[b] for b,v in probs.items())
                b = state.policy
                if last is not None and b.policy_id != last:
                    change = episode
                last = b.policy_id
                trace,reward = play(game,P[i],b,stream(seed,'episode',episode))
                agent.end_episode(trace,reward)
                state.update(None,reward)
                key = (tuple(sorted(probs.items())),eps)
                if key not in oracle_values:
                    try:
                        oracle_values[key] = frontier(risk,c,ref-eps)[1]
                    except InfeasibleFrontier:
                        oracle_values[key] = np.nan
                rows.append(dict(method=cfg['method'],seed=cfg['seed'],mode=mode,epsilon=float(eps),horizon=horizon,
                                 opponent=opponent.identity,family=opponent.family,match=index,episode=episode,
                                 actor=P[i].policy_id,mixture=x.tolist(),reward=reward,raw_reward=reward*game.scale,
                                 since_switch=episode-change if change is not None else -1,
                                 regret=oracle_values[key]-float(x@c),independent_worst=float(min(x@test_risk)),
                                 common_worst=float(min(x@risk)),lp_errors=len(agent.errors)))
        yield pd.DataFrame(rows)


def verify_splits(manifest, opponents):
    for field in ('identity','lineage'):
        trained = {row[field] for members in manifest.values() for row in members}
        if trained.intersection(getattr(o,field) for o in opponents):
            raise ValueError(f'Test opponent shares training {field}')


def merge_match_parts(paths, output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source_schema = pq.ParquetFile(paths[0]).schema_arrow
    epsilon_index = source_schema.get_field_index('epsilon')
    schema = source_schema.set(epsilon_index, pa.field('epsilon', pa.float64())).remove_metadata()
    tmp = output.with_suffix('.partial')
    with pq.ParquetWriter(tmp, schema) as writer:
        for path in paths:
            part = pq.ParquetFile(path)
            for i in range(part.num_row_groups):
                writer.write_table(part.read_row_group(i).cast(schema))
    os.replace(tmp, output)


def evaluate(game,cfg,run,suite):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dace.checkpoints import load_population
    from dace.context import load_context
    from dace.banks import build_bank
    from dace.audit import audit
    final = require_final(run,cfg)
    P,Q,_,M,_,ref = load_population(run,final['version'])
    if 'screening' in final and not (run/'exact_audit.json').exists():
        audit_frozen_options(game, P, final, run)
    seed = cfg['seed']
    opponents,targets = build_bank(game,cfg,seed,'test')
    split_file = run/'context_split.json'
    if split_file.exists():
        verify_splits(json.loads(split_file.read_text()),opponents)
    json_file(run/'test_split.json',[dict(identity=o.identity,lineage=o.lineage,family=o.family)
                                     for o in opponents])
    _,risks = build_bank(game,cfg,seed,'risk')
    _,holdout = build_bank(game,cfg,seed,'holdout')
    cache = PayoffCache(game,cfg,seed,run)
    if suite in ('all','frontier') and not (run/'static.csv').exists():
        frontiers(game,run,cfg,cache,risks,targets,holdout)
    if suite == 'frontier':
        return
    needs_model = any(m in {'lp','interpolation','argmax','no_history','random_context'}
                      for m in deployment_modes(cfg['method']))
    model = load_context(game,P,cfg,run) if needs_model else None
    if suite in ('all','adaptation') and not (run/'summary.csv').exists():
        risk,test_risk,target = [cache.matrix(P,pool) for pool in (risks,holdout,targets)]
        baseline = relative_floor(risk, final['anchor'], 0.)
        lookup = {b.policy_id:c for b,c in zip(targets,target.T)}
        cache.save()
        # A partition is committed after an independent mode/budget/horizon finishes.
        # Reassemble it row-group by row-group to bound RAM on the full test bank.
        parts = run/'match_parts'
        parts.mkdir(exist_ok=True)
        paths = []
        for mode,eps,horizon in combinations(cfg):
            make = factory(P,M,final,model,mode,eps)
            tag = f'{mode}-{eps:g}-{horizon}'
            path = parts/(tag+'.parquet')
            paths.append(path)
            if path.exists():
                continue
            tmp = path.with_suffix('.partial')
            writer = None
            summaries,curves = [],[]
            try:
                for frame in eval_matches(game,P,opponents,lookup,risk,test_risk,baseline,cfg,mode,eps,horizon,make):
                    table = pa.Table.from_pandas(frame,preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(tmp,table.schema)
                    writer.write_table(table)
                    summaries.append(summarize(frame))
                    keys = ['method','seed','mode','epsilon','horizon','opponent','episode']
                    curves.append(frame.groupby(keys,as_index=False).reward.mean())
            finally:
                if writer is not None:
                    writer.close()
            as_csv(pd.concat(curves),parts/(tag+'.curve.csv'))
            as_csv(pd.concat(summaries),parts/(tag+'.summary.csv'))
            os.replace(tmp,path)
        merge_match_parts(paths, run/'match_returns.parquet')
        for suffix,filename in [('curve','adaptation_curve.csv'),('summary','summary.csv')]:
            as_csv(pd.concat([pd.read_csv(p.with_suffix('.'+suffix+'.csv')) for p in paths]),run/filename)
        # The final files have all been atomically published; drop only our duplicate shards.
        for path in paths:
            for owned in [path,path.with_suffix('.curve.csv'),path.with_suffix('.summary.csv')]:
                owned.unlink(missing_ok=True)
    if suite in ('all','audit') and not (run/'audit.csv').exists():
        rows = []
        for mode,eps,horizon in combinations(cfg):
            make = factory(P,M,final,model,mode,eps)
            tag = f'{mode}-{eps:g}-{horizon}'
            for row in audit(game,P,make,horizon,cfg,seed,run,tag):
                rows.append(dict(method=cfg['method'],seed=seed,mode=mode,epsilon=eps,horizon=horizon,**row))
        as_csv(pd.DataFrame(rows),run/'audit.csv')
