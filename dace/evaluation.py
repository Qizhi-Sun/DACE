"""Comparable frontiers, independent match evaluation and seed-level statistics."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from dace.experiment import json_file, stream, require_final
from dace.deployment import agent_factory, combinations, needs_context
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
    if 'lp_attempted' in frame:
        grouped = frame.groupby(group)
        result['lp_attempts'] = grouped.lp_attempted.sum()
        result['lp_solved'] = grouped.lp_solved.sum()
        result['min_slack'] = grouped.lp_min_slack.min()
        result['max_abs_dual_gap'] = frame.assign(gap=frame.lp_dual_gap.abs()).groupby(group).gap.max()
        result['mean_support'] = frame.assign(support=frame.mixture.map(
            lambda x: np.count_nonzero(np.asarray(x) > 1e-8))).groupby(group).support.mean()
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
        if cfg.get('risk_search'):
            stat['static_estimator'] = 'sampled_frontier_only'
        elif game.name in ('kuhn_poker','leduc_poker'):
            from dace.poker import static_poker
            stat.update(static_poker(game, P, Q, M))
            stat['unilateral_exploitability'] = max(0.,ref-stat['worst_response_return'])
        else:
            from dace.static_audit import static_sampled
            stat.update(static_sampled(game,P,Q,M,ref,cfg,cfg['seed'],run,version))
        stats.append(stat)
        cache.save()
    as_csv(pd.DataFrame(rows),run/'frontier.csv')
    as_csv(pd.DataFrame(stats),run/'static.csv')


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
                lp = agent.last_lp or {}
                rows.append(dict(lp_attempted=agent.last_lp is not None, lp_solved='value' in lp,
                                 lp_error=lp.get('error', ''), lp_value=lp.get('value', np.nan),
                                 lp_dual_gap=lp.get('dual_gap', np.nan),
                                 lp_min_slack=lp.get('min_slack', np.nan),
                                 method=cfg['method'],seed=cfg['seed'],mode=mode,epsilon=float(eps),horizon=horizon,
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
    if cfg.get('risk_search') and suite in ('all', 'audit') and not (run/'coverage.csv').exists():
        from dace.risk import audit_bank, MatchSampler
        from dace.lp import padded_anchor
        sampler = MatchSampler(game)
        if game.name in ('kuhn_poker','leduc_poker'):
            from dace.poker import PokerSampler
            sampler = PokerSampler(game)
        opts = cfg['risk_search']
        rows = audit_bank(sampler, P, holdout, M, padded_anchor(final['anchor'], len(P)),
                          cfg['risk_grid'][0], seed, opts['checks'], opts['error'])
        as_csv(pd.DataFrame(rows), run/'coverage.csv')
    if suite in ('all','frontier') and not (run/'static.csv').exists():
        frontiers(game,run,cfg,cache,risks,targets,holdout)
    if suite == 'frontier':
        return
    model = load_context(game,P,cfg,run) if needs_context(cfg['method']) else None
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
            make = agent_factory(P, M, final, model, mode, eps, method=cfg['method'])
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
    if (not cfg.get('risk_search') and suite in ('all', 'adaptation') and game.name in ('leduc_poker', 'kuhn_poker')
            and not (run/'online_risk.csv').exists()):
        from dace.poker import audit_mixtures
        with pq.ParquetFile(run/'match_returns.parquet') as file:
            batches = file.iter_batches(batch_size=512, columns=['mode', 'epsilon', 'horizon', 'mixture'])
            rows = audit_mixtures(game, P, final['anchor'], batches)
        as_csv(pd.DataFrame(rows), run/'online_risk.csv')
    if suite in ('all','audit') and not (run/'audit.csv').exists():
        rows = []
        for mode,eps,horizon in combinations(cfg):
            make = agent_factory(P, M, final, model, mode, eps, method=cfg['method'])
            tag = f'{mode}-{eps:g}-{horizon}'
            for row in audit(game,P,make,horizon,cfg,seed,run,tag):
                rows.append(dict(method=cfg['method'], seed=seed, mode=mode, epsilon=eps,
                                 horizon=horizon, **row))
        as_csv(pd.DataFrame(rows), run/'audit.csv')
