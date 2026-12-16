"""Draw the three-stage comparison, keeping the original choice of mixture weights."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUT=Path('outputs_relative/ablation')
BOUND=.025
INK='#172d45'
GRAY='#4e647a'
RED='#b3432e'
COLORS={11:'#1768a1',22:'#008372',33:'#995592'}
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,
                     'text.color':INK,'axes.labelcolor':GRAY,'axes.edgecolor':'#cad4dc',
                     'axes.unicode_minus':False,'xtick.color':GRAY,'ytick.color':GRAY,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'xtick.major.size':0,'ytick.major.size':0,'svg.fonttype':'path'})


def save(fig,name):
    for fmt in ('png','svg'):
        fig.savefig(OUT/(name+'.'+fmt),dpi=150,facecolor='white')
    plt.close(fig)


def points(ax,d,x,y):
    for seed,c in COLORS.items():
        sub=d[d.seed==seed]
        ax.scatter(sub[x],sub[y],s=30,color=c,edgecolors='white',lw=.4,alpha=.77,zorder=3)


def legend():
    return [Line2D([],[],marker='o',ls='',color=c,label=f'种子 {s}') for s,c in COLORS.items()]


def stages(data):
    fig,axes=plt.subplots(1,3,figsize=(15.4,7.35),sharex=True,sharey=True)
    fig.subplots_adjust(left=.076,right=.975,top=.69,bottom=.216,wspace=.105)
    fig.text(.045,.914,'混合后，153 个候选的可利用度增幅已全部达标',fontsize=23,weight='bold')
    fig.text(.045,.855,'每个点代表一套固定打法。三幅图采用相同坐标，均与各自种子的热启动 Nash 比较。',fontsize=13,color=GRAY)
    groups=[('01   原始 Actor',data,'raw'),('02   按训练时比例混合',data,'mix'),('03   审核后保留',data[data.kept],'mix')]
    for i,(ax,(title,g,prefix)) in enumerate(zip(axes,groups)):
        x,y=prefix+'_risk',prefix+'_gain'
        ax.set(xlim=(-.055,.094),ylim=(-.019,.052),
               xticks=[-.04,0,.025,.05,.085],yticks=[-.01,0,.01,.02,.03,.04,.05])
        ax.set_xticklabels(['−0.04','0','0.025','0.05','0.085'])
        ax.axvspan(BOUND,.1,color='#fff3ea',zorder=0)
        ax.grid(color='#e1e8ed',linewidth=.7,zorder=0)
        ax.axhline(0,color=GRAY,lw=.9)
        ax.axvline(0,color=GRAY,lw=.9)
        ax.axvline(BOUND,color=RED,lw=1.6,ls='--')
        points(ax,g,x,y)
        if i==1:
            cut=g[~g.kept]
            ax.scatter(cut[x],cut[y],s=70,facecolors='none',edgecolors='#282f3a',lw=.95,zorder=4)
        ax.scatter(0,0,marker='*',s=160,color=INK,zorder=5)
        ax.text(0,1.185,title,transform=ax.transAxes,weight='bold',fontsize=15)
        ax.text(0,1.058,f'{len(g)} 项   ·   {int((g[x]>BOUND).sum())} 项超限   ·   平均增益 {g[y].mean():+.5f}',
                transform=ax.transAxes,color=GRAY,fontsize=11)
        ax.tick_params(axis='x',labelsize=10,pad=7)
    axes[0].set_ylabel('四类固定对手的平均收益增量',fontsize=12)
    fig.text(.52,.118,'可利用度增幅（越小越好）',ha='center',fontsize=12,color=GRAY)
    fig.legend(handles=legend()+[Line2D([],[],color=INK,marker='*',ls='',ms=12,label='热启动 Nash'),
               Line2D([],[],color=RED,ls='--',label='门槛 0.025'),
               Line2D([],[],marker='o',markerfacecolor='none',color=INK,ls='',ms=8,label='后续被淘汰的 18 项（中图）')],
               loc='lower center',bbox_to_anchor=(.5,.018),frameon=False,ncol=6,fontsize=11)
    save(fig,'stages')


def paired(data):
    fig,axes=plt.subplots(1,2,figsize=(13.6,7.55))
    fig.subplots_adjust(left=.086,right=.96,bottom=.218,top=.70,wspace=.205)
    fig.text(.052,.915,'同一批候选，两种风险指标给出了不同答案',fontsize=21,weight='bold')
    fig.text(.052,.854,'横轴为混合前，纵轴为混合后。右下区域表示混合后从超限变为达标。空心圈标出后续被淘汰的候选。',color=GRAY,fontsize=12)
    for ax,title,col,xlim,ylim in [
        (axes[0],'真实可利用度增幅','risk',(-.055,.094),(-.05,.036)),
        (axes[1],'最终风险库内的最大逐对手损失','pool_loss',(.00,.15),(.01,.038))]:
        x,y='raw_'+col,'mix_'+col
        ax.set(xlim=xlim,ylim=ylim)
        ax.fill_between([BOUND,xlim[1]],ylim[0],BOUND,color='#e4f5ee')
        ax.axhspan(BOUND,ylim[1],color='#fff1e8')
        ax.axvline(BOUND,ls='--',lw=1.3,color=RED)
        ax.axhline(BOUND,ls='--',lw=1.3,color=RED)
        ax.grid(color='#dbe4ea',linewidth=.7)
        points(ax,data,x,y)
        cut=data[~data.kept]
        ax.scatter(cut[x],cut[y],s=70,facecolors='none',edgecolors=INK,lw=.95,zorder=4)
        ax.set_xlabel('混合前',labelpad=7)
        ax.set_ylabel('混合后',labelpad=5)
        ax.text(0,1.17,title,transform=ax.transAxes,fontsize=15,weight='bold')
        counts=[int((d[c]>BOUND).sum()) for d,c in [(data,x),(data,y),(data[data.kept],y)]]
        ax.text(0,1.055,'超限数量    %d  →  %d  →  %d   （原始、混合、审核后）'%tuple(counts),
                transform=ax.transAxes,fontsize=11,color=GRAY)
    fig.legend(handles=legend()+[Line2D([],[],color=RED,ls='--',label='门槛 0.025')],
               loc='lower center',bbox_to_anchor=(.5,.019),ncol=4,frameon=False)
    save(fig,'paired')


if __name__=='__main__':
    d=pd.read_csv(OUT/'pairs.csv')
    stages(d)
    paired(d)
