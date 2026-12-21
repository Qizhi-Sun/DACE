"""Summaries and figures for the three paired experiments."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ablation import ARMS, SEEDS, ROOT, BUDGET
from experiments.history import schedule, HORIZONS
from experiments.paired import csv

A = ROOT / "ablation"
H = ROOT / "history"
OUT = ROOT / "report"
NAMES = {
    "target": "只练目标",
    "uniform": "风险均匀",
    "fixed": "固定各半",
    "shuffle": "打乱权重",
    "dual": "完整对偶",
    "anchor": "冻结基准",
    "empty": "空历史 LP",
    "static": "平均目标 LP",
    "specialist": "GRU 选专长",
    "lp": "GRU + LP",
    "uniform17": "专长等权",
    "argmax": "GRU 贪心",
}
COLORS = {
    "target": "#88745C",
    "uniform": "#808898",
    "fixed": "#BD4E20",
    "shuffle": "#8761A0",
    "dual": "#126CB0",
    "static": "#566678",
    "empty": "#8B69A7",
    "specialist": "#00846E",
    "lp": "#1863A4",
}


def ablation():
    s = pd.read_csv(A / "summary.csv")
    steps = pd.concat([pd.read_csv(A / str(seed) / arm / "steps.csv") for seed in SEEDS for arm in ARMS])
    assert len(steps) == 170 and (steps.steps == 100000).all()
    assert (steps.groupby(["seed", "block"]).target.nunique() == 1).all()
    assert (steps.groupby(["seed", "arm"]).target.nunique() == 17).all()
    stats = steps.groupby("arm").agg(
        improves=("delta", lambda x: (x > 1e-6).sum()),
        mean_delta=("delta", "mean"),
        task=("target_probability", "mean"),
        actual=("sampled_target", "mean"),
    )
    csv(OUT / "training.csv", stats.reset_index())
    last = s[s.block == 17]
    cap = []
    for limit in [0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050, 0.060, 0.075]:
        for arm in ARMS:
            feasible = last[(last.risk <= limit) & (last.arm == arm)]
            winner = feasible.nlargest(1, "gain")
            cap.append(
                dict(
                    limit=limit,
                    arm=arm,
                    **(winner.iloc[0][["epsilon", "risk", "gain"]].to_dict() if len(winner) else {}),
                )
            )
    csv(OUT / "budget_comparison.csv", pd.DataFrame(cap))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.35), layout="constrained")
    for arm, marker in zip(["target", "uniform", "shuffle", "fixed", "dual"], ["v", "D", "^", "s", "o"]):
        part = s[(s.arm == arm) & (s.epsilon == BUDGET)].sort_values("block")
        style = dict(color=COLORS[arm], label=NAMES[arm], marker=marker, ms=5, lw=1.85)
        left.plot(part.block, part.gain, **style)
        q = last[last.arm == arm].sort_values("epsilon")
        right.plot(q.risk, q.gain, **style)
        v = q[q.epsilon == BUDGET].iloc[0]
        right.scatter(
            v.risk,
            v.gain,
            facecolors="white",
            edgecolors=COLORS[arm],
            marker=marker,
            s=100,
            lw=1.8,
            zorder=4,
        )
    left.set(xticks=[0, 5, 10, 17], xlabel="新增 Actor 数量", ylabel="相对冻结基准的平均收益增量")
    left.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    left.set_title("（a）固定风险库，内部预算 0.025", loc="left")
    right.axvline(0.025, ls="--", color="#4B5563", lw=1)
    right.set(xlabel="独立审核最大退化（两种子取较大值）", ylabel="相对冻结基准的平均收益增量")
    right.set_title("（b）扩张 17 次后，按八档预算重新求解", loc="left")
    save(fig, "expansion")


def save(fig, key):
    for ax in fig.axes:
        ax.grid(axis="y", lw=0.7, color="#DDE3EB")
        ax.set_axisbelow(True)
    for suffix in ["pdf", "png"]:
        fig.savefig(OUT / f"{key}.{suffix}", dpi=165)
    plt.close(fig)


def history():
    records = pd.concat([pd.read_csv(H / str(s) / "matches.csv") for s in SEEDS], ignore_index=True)
    keys = ["seed", "opponent", "trial", "horizon"]
    assert len(records) == len(SEEDS) * 56 * 16 * len(list(schedule())) * len(HORIZONS)
    assert not records.duplicated(keys + ["mode", "epsilon"]).any()
    assert not records.isna().any().any()
    assert (records.loc[records["mode"] == "anchor", ["risk", "peak", "over"]] == 0).all().all()
    for mode in ["anchor", "static", "empty", "lp", "specialist"]:
        # Non-LP controls have no sweep. For the other methods pair equal budgets.
        q = records[records["mode"] == mode]
        join = keys.copy()
        if mode in ("static", "lp", "specialist"):
            records["pair_budget"] = records.epsilon.replace(0.0, BUDGET)
            q = q.assign(pair_budget=q.epsilon)
            join.append("pair_budget")
        paired = q[join + ["reward", "conditional"]].rename(columns={"reward": "v", "conditional": "cv"})
        records = records.merge(paired, on=join, how="left", validate="many_to_one")
        records["vs_" + mode] = records.reward - records.v
        records["cond_vs_" + mode] = records.conditional - records.cv
        records = records.drop(columns=["v", "cv"])
    assert not records.isna().any().any()
    cols = ["mode", "epsilon", "horizon"]
    fields = ["reward", "conditional", "risk", "over"] + [
        k for k in records if k.startswith(("vs_", "cond_vs_"))
    ]
    for key, extra in [("online", []), ("online_seed", ["seed"]), ("online_family", ["family"])]:
        by = records.groupby(cols + extra)
        agg = by[fields].mean()
        agg["peak"] = by.peak.max()
        csv(OUT / f"{key}.csv", agg.reset_index())
    # Monte Carlo error of paired match returns, conditional on these exact agents/opponents.
    rows = []
    for col in ["vs_anchor", "vs_static", "vs_empty", "vs_specialist", "cond_vs_static", "cond_vs_specialist"]:
        part = records.groupby(cols + ["seed", "opponent"])[col].agg(["var", "count", "mean"])
        part["mean_var"] = part["var"] / part["count"]
        for index, g in part.groupby(level=[0, 1, 2]):
            delta = g["mean"].mean()
            half = 1.96 * np.sqrt(g.mean_var.sum()) / len(g)
            rows.append(
                dict(zip(cols, index), contrast=col, delta=delta, lo=delta - half, hi=delta + half)
            )
    csv(OUT / "paired_intervals.csv", pd.DataFrame(rows))
    f = pd.read_csv(OUT / "online.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.35), layout="constrained")
    for mode, marker in zip(["empty", "static", "specialist", "lp"], ["D", "s", "^", "o"]):
        t = f[f["mode"] == mode]
        part = t[t.epsilon == BUDGET].sort_values("horizon")
        style = dict(color=COLORS[mode], label=NAMES[mode], marker=marker, lw=1.85, ms=5)
        left.plot(part.horizon, part.vs_anchor, **style)
        if mode == "empty":
            continue
        q = t[t.horizon == 32].sort_values("epsilon")
        right.plot(q.risk, q.vs_anchor, **style)
        assert q.risk.is_monotonic_increasing
    left.set(xticks=HORIZONS, xlabel="已完成手数", ylabel="相对冻结基准的实际单手收益增量")
    left.set_title("（a）不同历史长度，内部预算 0.025", loc="left")
    left.legend(frameon=False, fontsize=8.5, ncol=2)
    left.margins(y=0.25)
    right.axvline(0.025, ls="--", color="#4B5563", lw=1)
    right.set(xlabel="逐手最大审核退化的均值", ylabel="相对冻结基准的实际单手收益增量")
    right.set_title("（b）32 手，预算从左到右为 0.015、0.025、0.040", loc="left")
    right.margins(x=0.17, y=0.18)
    save(fig, "history")
    return f


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    ablation()
    f = history()
    print(
        f[f.horizon == 32][
            ["mode", "epsilon", "vs_anchor", "vs_static", "cond_vs_anchor", "risk", "peak", "over"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
