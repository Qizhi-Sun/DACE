"""Play adaptive DACE head to head with standard Nash-PSRO and PPO self-play."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dace.context import load_context
from dace.crossplay import SwappedLeducPolicy, play_matches, summarize_matches
from dace.engine import Game
from dace.evaluation import as_csv
from dace.deployment import agent_factory
from dace.experiment import config, file_hash, json_file, lock, require_final, write_text
from dace.lp import nash
from dace.checkpoints import load_population
from scripts.report_style import REPORT_STYLE


OPPONENTS = {"nash_standard": "标准 Nash-PSRO", "selfplay": "PPO 自博弈"}
POSITIONS = {"first": "DACE 先手", "second": "DACE 后手", "balanced": "先后手等权"}


def load_run(path, method, seed):
    cfg = config(path/"config_resolved.yaml")
    if cfg["method"] != method or cfg["seed"] != seed:
        raise ValueError(f"Unexpected method or seed in {path}")
    state = require_final(path,cfg)
    return cfg,state,load_population(path,state["version"])


@plt.rc_context(REPORT_STYLE)
def plot_summary(summary, output):
    fig,ax = plt.subplots(figsize=(10,5.6),layout="constrained")
    order = ["first","second","balanced"]
    for i,(key,label) in enumerate(OPPONENTS.items()):
        rows = summary[summary.opponent.eq(key)].set_index("position").loc[order]
        x = np.arange(len(order))+(-.17 if i==0 else .17)
        errors = rows.avg_hand_return - rows.low95
        ax.bar(x, rows.avg_hand_return, width=.30,
               yerr=errors if errors.notna().all() else None,
               capsize=3, error_kw={"elinewidth": 1.1}, label=label, color=f"C{i}")
    ax.axhline(0, color="#555555", lw=.8)
    ax.set(title="完整 DACE 直接对战", xticks=list(range(3)),
           xticklabels=[POSITIONS[k] for k in order], ylabel="DACE 归一化单局平均收益")
    ax.grid(False, axis="x")
    ax.legend()
    fig.savefig(output/"crossplay.png",dpi=165)
    plt.close(fig)


def publish(output, draws, settings):
    summary = summarize_matches(draws)
    as_csv(summary,output/"summary.csv")
    partial = output/"match_returns.partial"
    draws.to_parquet(partial,index=False)
    partial.replace(output/"match_returns.parquet")
    plot_summary(summary,output)
    seed,hands,matches,epsilon = (settings[k] for k in ("seed","hands","matches","epsilon"))
    lines = ["# Leduc 直接对战结果","",
             f"训练种子 {seed}。每个对手先手与后手各 {matches} 场，每场 {hands} 局。"
             f"DACE 使用风险预算 ε={epsilon:g}，每局根据已结束历史更新一次混合概率。","",
             f'每次独立训练使用 {settings["training_steps"]:,} 个受训方决策步。'
             'DACE 为先手和后手各训练一次。'
             '标准 Nash-PSRO 每轮让双方针对同一轮前的混合各训练一个响应。'
             '自博弈使用一套共享网络。两个对手均在比赛开始前冻结。',"",
             '正的单局收益表示 DACE 获胜方向。场胜负按该场筹码净收益判断。'
             '先后手等权行把同一编号的先手场和后手场合在一起判胜负。'
             '95% 区间度量同一训练种子下的对局抽样变化。',"",
             "| 对手 | 位置 | 单局平均收益 | 95% 区间 | 场胜 / 平 / 负 |",
             "| --- | --- | ---: | ---: | ---: |"]
    for key in OPPONENTS:
        rows = summary[summary.opponent.eq(key)].set_index("position")
        for position in POSITIONS:
            s=rows.loc[position]
            ci="—" if pd.isna(s.low95) else f"[{s.low95:+.4f}, {s.high95:+.4f}]"
            lines.append(f'| {OPPONENTS[key]} | {POSITIONS[position]} | {s.avg_hand_return:+.4f} '
                         f'| {ci} | {int(s.win)} / {int(s.tie)} / {int(s.loss)} |')
    lines += ["", "![DACE 直接对战净收益](crossplay.png)", "",
              "柱高是 DACE 的单局平均收益，误差线是 95% 区间。", "",
              "[汇总数据](summary.csv) · [逐局记录](match_returns.parquet) · [设置](config.json)", ""]
    write_text(output/"报告.md","\n".join(lines))


def run_crossplay(cfg, seed=11, hands=64, matches=128, epsilon=.025, device="cpu"):
    if cfg["game"] != "leduc_poker" or cfg["game_params"].get("starting_player",0)!=0:
        raise ValueError("Use a two-player Leduc config with player 0 starting")
    if hands<1 or matches<1 or not np.isfinite(epsilon) or epsilon<0:
        raise ValueError("Use positive hand and match counts and a finite nonnegative epsilon")

    root=Path(cfg["output_root"])
    base=root/cfg["label"]
    runs = {
        "first":base/"dace"/str(seed),
        "second":root/(cfg["label"]+"_second")/"dace"/str(seed),
        **{method:base/method/str(seed) for method in OPPONENTS},
    }
    loaded={}
    for name,path in runs.items():
        loaded[name]=load_run(path,name if name in OPPONENTS else "dace",seed)
    parameters=loaded["first"][0]["game_params"]
    for name,(spec,state,_) in loaded.items():
        if spec["game"]!="leduc_poker" or spec["game_params"] != (
                dict(parameters,starting_player=1) if name=="second" else parameters):
            raise ValueError(f"Unexpected game or position parameters in {runs[name]}")
    budgets={state["total_br_steps"] for _,state,_ in loaded.values()}
    if len(budgets)!=1:
        raise ValueError("DACE and both baselines must have identical training decision-step budgets")

    settings=dict(seed=seed,hands=hands,matches=matches,epsilon=epsilon,device=device,training_steps=budgets.pop(),
                  population={name:{"path": str(runs[name]),"version":state["version"],
                                    "policies": {key: rec["sha256"] for key,rec in state["registry"].items()}}
                              for name,(_,state,_) in loaded.items()},
                  context={position:file_hash(runs[position]/"context.pt") for position in POSITIONS if position!="balanced"})
    tag=f'H{hands}_eps{epsilon:g}_matches{matches}_{device.replace(":", "")}'
    output=base/"crossplay"/str(seed)/tag
    with lock(output/".lock"):
        settings_path=output/"config.json"
        if settings_path.exists() and json.loads(settings_path.read_text())!=settings:
            raise ValueError(f"Existing crossplay run has different inputs at {output}")
        if (output/"报告.md").is_file():
            return output
        json_file(settings_path,settings)

        torch.set_num_threads(cfg.get("torch_threads",1))
        P,Q,_,matrix,_,_=loaded["nash_standard"][2]
        x,y,_=nash(matrix)
        primary=loaded["selfplay"][2][0][0]
        opponents={
            "first":{"nash_standard": (Q,y),"selfplay": ([primary],[1.])},
            "second":{"nash_standard": ([SwappedLeducPolicy(a) for a in P],x),
                      "selfplay": ([SwappedLeducPolicy(primary)],[1.])},
        }
        parts=[]
        for position in ("first","second"):
            spec,_,(actors,_,_,M,_,ref)=loaded[position]
            game=Game(spec["game"],spec["game_params"])
            model=load_context(game,actors,dict(spec,device=device),runs[position])
            make_agent=agent_factory(actors,M,loaded[position][1],model,"lp",epsilon)
            for key,(rivals,probs) in opponents[position].items():
                part=output/f"{position}_{key}.parquet"
                parts.append(part)
                if part.exists():
                    continue
                draws=pd.DataFrame(play_matches(game,actors,make_agent,rivals,probs,seed,hands,matches,position,key))
                progress=part.with_suffix(".partial")
                draws.to_parquet(progress,index=False)
                progress.replace(part)
                print(f"{position} vs {key}: {matches} matches",flush=True)
        publish(output,pd.concat([pd.read_parquet(p) for p in parts],ignore_index=True),settings)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/leduc.yaml"))
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--hands",type=int,default=64)
    parser.add_argument("--matches",type=int,default=128)
    parser.add_argument("--epsilon",type=float,default=.025)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    print(run_crossplay(config(args.config),args.seed,args.hands,args.matches,args.epsilon,args.device))


if __name__=="__main__":
    main()
