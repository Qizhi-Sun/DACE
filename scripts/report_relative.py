"""Rebuild the Leduc results and figures from evaluate_relative.py outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

OUT=Path('outputs_relative/results')
ROOT=Path('outputs_relative/leduc/relative')
seeds=[11,22,33]
fixed=['raise_often','call_often','fold_often','uniform']
labels=['偏加注','偏跟注','偏弃牌','均匀随机','跨种子反制','加注转弃牌','弃牌转加注']
cases=fixed+['cross','raise_fold','fold_raise']
C=['#166d9d','#008772','#ad5893']
ink='#172d45'
light='#e3eaf0'
gray='#56697d'
red='#bc492c'
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':12,
                     'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':light,
                     'axes.unicode_minus':False,'xtick.color':gray,'ytick.color':gray,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'xtick.major.size':0,'ytick.major.size':0,'svg.fonttype':'path'})


def page(title, subtitle):
    fig=plt.figure(figsize=(12,7),facecolor='white')
    fig.text(.055,.912,title,fontsize=22,weight='bold')
    fig.text(.055,.854,subtitle,fontsize=12,color=gray)
    return fig


def save(fig,name,foot):
    fig.text(.055,.046,foot,color=gray,fontsize=10)
    for ext in ('png','svg'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=165)
    plt.close(fig)


def risk(a):
    fig=page('可利用度增幅全部达标，逐对手收益仍有缺口',
             '每个点是一项冻结打法。虚线为 0.025 门槛，右侧标注各组最大值。')
    ax=fig.add_axes([.21,.17,.715,.57])
    cols=['increase','pool_loss','near_loss','cross_loss','full_loss']
    names=['真实可利用度增幅','本种子风险库','相似对手（九成重合）','跨种子风险库','完整对手空间']
    rng=np.random.default_rng(16)
    ax.axvspan(.025,.133,color='#fff5ef')
    ax.axvline(.025,c=red,ls='--',lw=1.5)
    ax.axvline(0,c=gray,alpha=.5,lw=.8)
    for i,col in enumerate(cols):
        y=4-i
        ax.axhline(y,c=light,zorder=-1)
        for seed,c in zip(seeds,C):
            values=a[a.seed==seed][col]
            ax.scatter(values,y+rng.uniform(-.19,.19,len(values)),s=21,color=c,alpha=.64,lw=0)
        ax.text(.13,y,f'{a[col].max():.5f}',ha='right',va='center',weight='bold',
                color=red if a[col].max()>.025 else ink)
    ax.axhline(3.5,c=gray,lw=1,ls=':')
    ax.set(xlim=(-.05,.133),ylim=(-.48,4.5),yticks=range(5),yticklabels=names[::-1],
           xticks=[-.04,-.02,0,.025,.05,.075,.10])
    ax.legend(handles=[Line2D([],[],color=c,marker='o',ls='',label=f'种子 {s}') for s,c in zip(seeds,C)],
              loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,frameon=False,fontsize=11)
    save(fig,'risk','首行分别求两套策略的最坏收益再相减。其余各行让同一个对手对阵两套策略，再取最大收益损失。')


def benefits(t):
    fig=page('对不同打法的收益变化','相对热启动固定 Nash 的归一化单手期望收益增量。每组对三个种子等权平均。')
    ax=fig.add_axes([.165,.165,.755,.59])
    tab=t.groupby('group')[['gain','static_gain']].mean().loc[cases]
    lo=min(tab.min().min(),0)-.011
    hi=tab.max().max()+.016
    y=np.arange(len(labels))[::-1]
    ax.axvline(0,c=ink,lw=1)
    ax.grid(axis='x',color=light)
    ax.set_axisbelow(True)
    for dy,col,label,color in ((.17,'gain','GRU 自适应','#007f72'),(-.17,'static_gain','固定使用训练目标均值最高的选项','#91adc6')):
        val=tab[col].values
        ax.barh(y+dy,val,height=.29,label=label,color=color)
        for yi,v in zip(y,val):
            ax.text(v+np.sign(v)*.001,yi+dy,f'{v:+.4f}',va='center',ha='left' if v>=0 else 'right',
                    fontsize=10,color=red if v<0 else ink)
    ax.axhline(2.5,c=gray,lw=.8,ls=':')
    ax.set(yticks=y,yticklabels=labels,xlim=(lo,hi),ylim=(-.5,6.5))
    ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.00),ncol=2,fontsize=11)
    save(fig,'gains','每个条件 128 场，每场 64 手。跨种子反制取 6 个训练阶段的对手。变招发生在第 17 手，图中报告整场均值。')


def frontier(k, t):
    fig=page('单个冻结选项的风险与收益','四类固定对手等权。相对热启动固定 Nash，越靠左表示可利用度越低，越靠上表示收益越高。')
    ax=fig.add_axes([.135,.21,.79,.565])
    ax.axvline(0,lw=1,c=gray)
    ax.axhline(0,lw=1,c=gray)
    ax.axvline(.025,ls='--',c=red,lw=1.5)
    ax.grid(color=light,zorder=-3)
    ax.set_axisbelow(True)
    for s,c in zip(seeds,C):
        a=k[k.seed==s]
        ax.scatter(a.increase,a.fixed_gain,s=44,c=c,alpha=.72,edgecolors='white',lw=.5,label=f'种子 {s}')
        q=t[(t.seed==s)&t.group.isin(fixed)]
        ax.scatter(q.max_risk.max(),q.gain.mean(),marker='D',s=118,c=c,edgecolors=ink,lw=1.5,zorder=6)
    ax.scatter(0,0,c=ink,marker='*',s=220,zorder=6,label='固定 Nash')
    ax.scatter([],[],marker='D',s=70,color='white',edgecolors=ink,label='GRU 实测')
    ax.set(xlim=(-.05,.03),ylabel='平均收益增量',xlabel='可利用度增幅')
    ax.text(.024, .04,'门槛 0.025',rotation=90,transform=ax.get_xaxis_transform(),color=red,ha='right',fontsize=10)
    ax.legend(ncol=5,bbox_to_anchor=(0,1.012),loc='lower left',frameon=False,fontsize=10.5)
    save(fig,'frontier','圆点为全部 135 个新增选项。菱形横坐标取实际选过的选项中最大风险增幅（含首手基准），纵坐标取自适应平均收益增量。')


def main():
    a=pd.concat(pd.read_csv(OUT/f'audit_{s}.csv') for s in seeds)
    k=a[a.kept].copy()
    t=pd.concat(pd.read_csv(OUT/f'play_{s}.csv') for s in seeds)
    t['group']=t.case.where(~t.case.str.startswith('cross_'),'cross')
    for col in ['static','zero','oracle']:
        t[col+'_gain']=t[col]-t.baseline
    t['vs_zero']=t.adaptive-t.zero
    t['vs_static_matched']=t.gain-t.static_gain*(t.hand>1)
    assert len(t)==3*12*64
    count=[]
    for s in seeds:
        gains=[]
        for case in fixed:
            z=np.load(OUT/f'{s}_{case}.npz')
            values=z['values'][:,0]
            gains.append(values-values[0])
            choose=z['choices']
            chk=t[(t.seed==s)&(t.case==case)]
            np.testing.assert_allclose(values[choose].mean(axis=1),chk.adaptive,atol=1e-9)
            freq=np.bincount(choose[1:].ravel(),minlength=len(values))/choose[1:].size
            count.append(dict(seed=s,case=case,top=freq.argmax(),fraction=freq.max(),
                              used=(freq>0).sum(),best=values.argmax(),best_fraction=freq[values.argmax()]))
        k.loc[k.seed==s,'fixed_gain']=np.mean(gains,axis=0)[1:]
    pd.DataFrame(count).to_csv(OUT/'selection.csv',index=False)
    k.to_csv(OUT/'options.csv',index=False)
    grouped=t.drop(columns=['hand']).groupby(['seed','group'])
    means=grouped.mean(numeric_only=True)
    means['max_risk']=grouped.max_risk.max()
    means.to_csv(OUT/'by_seed.csv')
    summary=means.drop(columns='static_id').groupby('group').mean()
    summary['max_risk']=means.groupby('group').max_risk.max()
    summary.to_csv(OUT/'summary.csv')
    risk(k)
    benefits(t)
    frontier(k,t)
    print(summary.round(5).to_string())
    print(t[t.group.isin(fixed)].groupby('seed').mean(numeric_only=True).round(5).to_string())


if __name__=='__main__':
    main()
