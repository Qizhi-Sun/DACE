"""Produce figures from measured runs, retaining one unit of replication per training seed."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from dace.evaluation import as_csv, intervals
from scripts.report_style import REPORT_STYLE


def read_runs(folder,filename):
    data = []
    for path in sorted(folder.glob('*/*/'+filename)):
        if not (path.parent/'config_resolved.yaml').exists():
            continue
        frame = pd.read_csv(path)
        frame['seed'] = int(path.parent.name)
        frame['method'] = path.parent.parent.name
        data.append(frame)
    return pd.concat(data,ignore_index=True) if data else pd.DataFrame()


def figure(out,data,x,y,groups,title,xlabel,ylabel,name):
    ci = intervals(data,[*groups,x],y)
    as_csv(ci,out/(name+'.csv'))
    fig,ax = plt.subplots(figsize=(8,5),layout='constrained')
    for key,group in ci.groupby(groups):
        group = group.sort_values(x)
        label = ' / '.join(map(str,key if isinstance(key,tuple) else (key,)))
        line, = ax.plot(group[x],group['mean'],marker='.',label=label)
        ax.fill_between(group[x],group.low,group.high,color=line.get_color(),alpha=.16)
    ax.set(xlabel=xlabel,ylabel=ylabel,title=title)
    ax.legend(fontsize='x-small',ncols=2)
    for fmt in ('pdf','svg','png'):
        fig.savefig(out/f'{name}.{fmt}',dpi=150)
    plt.close(fig)



def oracle_figures(final, out, game):
    """Report the epsilon-integrated curve only for fully feasible task grids."""
    import numpy as np
    records = []
    for (method, seed, target), data in final.groupby(['method','seed','target_id']):
        curve = data.sort_values('epsilon')
        complete = bool(curve.feasible.all())
        area = (np.trapezoid(curve.oracle_return,curve.epsilon)
                if complete and len(curve) > 1 else np.nan)
        records.append(dict(method=method,seed=seed,target=target,
                            feasible_fraction=curve.feasible.mean(),frontier_area=area))
    area = pd.DataFrame(records)
    as_csv(area,out/'frontier_area_by_target.csv')
    by_seed = area.groupby(['method','seed'],as_index=False).agg(
        frontier_area=('frontier_area',lambda x: x.mean(skipna=False)),
        feasible_fraction=('feasible_fraction','mean'))
    as_csv(intervals(by_seed,['method'],'frontier_area'),out/'frontier_area.csv')

    paired = final[final.feasible].groupby(['method','epsilon','seed'],as_index=False)[
        ['oracle_return','independent_worst']].mean()
    if paired.empty:
        return
    g = ['method','epsilon']
    scores = intervals(paired,g,'oracle_return').rename(columns={'mean':'oracle_return'})
    risks = paired.groupby(g,as_index=False).independent_worst.mean()
    scores = scores.merge(risks,on=g)
    as_csv(scores,out/'oracle_tradeoff.csv')
    fig,ax = plt.subplots(figsize=(8,5),layout='constrained')
    for method,curve in scores.groupby('method'):
        curve = curve.sort_values('epsilon')
        ax.plot(-curve.independent_worst,curve.oracle_return,'.-',label=method)
    ax.set(xlabel='Negative worst payoff on independent risk opponents',
           ylabel='Oracle return on feasible target tasks',title=game+' | population potential')
    ax.legend(fontsize='small')
    for ext in ('pdf','svg','png'):
        fig.savefig(out/f'oracle_tradeoff.{ext}',dpi=150)
    plt.close(fig)

@plt.rc_context(REPORT_STYLE)
def plot(root,game):
    folder = root/game
    out = folder/'figures'
    out.mkdir(parents=True,exist_ok=True)
    front = read_runs(folder,'frontier.csv')
    static = read_runs(folder,'static.csv')
    if len(front):
        # Only pair methods at their final frozen population snapshot.
        final = front[front.version == front.groupby(['method','seed']).version.transform('max')]
        figure(out,final,'epsilon','oracle_return',['method'],game+' | constrained potential',
               'Risk budget','Mean oracle return (feasible tasks)','frontier')
        figure(out,final,'epsilon','feasible',['method'],game+' | feasible coverage',
               'Risk budget','Fraction of feasible tasks','coverage')
        as_csv(final,out/'final_frontiers.csv')
        oracle_figures(final,out,game)
    if len(static):
        for y in ('marginal_contribution','unilateral_exploitability','nash_conv',
                  'sampled_nash_conv_lower_estimate','reference_relative_shortfall_estimate'):
            if y in static and static[y].notna().any():
                if y == 'marginal_contribution':
                    frame = static[static.stage != 'risk_b']
                    column, axis = 'population_size', 'Number of A policies'
                else:
                    frame = static
                    column, axis = 'version', 'Population checkpoint'
                figure(out,frame,column,y,['method'],game,axis,y.replace('_',' '),y)
    summary = read_runs(folder,'summary.csv')
    if len(summary):
        keys = ['method','mode','epsilon','horizon']
        for y in [c for c in summary if c.startswith(('first_','post_switch_'))]+['mean_return','cumulative_return','regret']:
            as_csv(intervals(summary,keys,y),out/f'summary_{y}.csv')
        for horizon,data in summary.groupby('horizon'):
            paired = data.groupby(keys+['seed'],as_index=False)[['independent_worst','mean_return']].mean()
            mean = paired.groupby(keys,as_index=False)[['independent_worst','mean_return']].mean()
            as_csv(mean,out/f'achieved_tradeoff_{horizon}.csv')
            fig,ax = plt.subplots(figsize=(8,5),layout='constrained')
            for (method,mode),g in mean.groupby(['method','mode']):
                g = g.sort_values('epsilon')
                ax.plot(-g.independent_worst,g.mean_return,'.-',label=f'{method} / {mode}')
            ax.set(xlabel='Negative mean worst payoff on independent risk opponents',
                   ylabel='Realized return against test opponents',title=f'{game} | {horizon} episodes')
            ax.legend(fontsize='x-small',ncols=2)
            for ext in ('pdf','svg','png'):
                fig.savefig(out/f'achieved_tradeoff_{horizon}.{ext}',dpi=150)
            plt.close(fig)
    curves = read_runs(folder,'adaptation_curve.csv')
    if len(curves):
        for (h,eps),g in curves.groupby(['horizon','epsilon']):
            figure(out,g,'episode','reward',['method','mode'],f'{game} | H={h}, ε={eps:g}',
                   'Episode in match','Mean normalized return',f'adaptation_{h}_{eps:g}')
    audit = read_runs(folder,'audit.csv')
    if len(audit):
        as_csv(intervals(audit[audit.selected],['method','mode','epsilon','horizon'],'heldout_return'),
               out/'audit_heldout.csv')
    if not any(len(d) for d in (front,static,summary,curves,audit)):
        raise FileNotFoundError(f'No measured runs under {folder}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('outputs'))
    p.add_argument('--game',required=True)
    a = p.parse_args()
    plot(a.root,a.game)


if __name__ == '__main__':
    main()
