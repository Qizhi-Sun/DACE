"""Development-only setting selection and paired, seed-level reporting."""

import numpy as np
import pandas as pd

from dace import checkpoints as store
from dace.experiment import write_text
from experiments.paired import csv

from .offline import EPS
from .setup import DEV


def panels(root, spec, dev):
    for seed in spec["seeds"]:
        if not spec["smoke"] and (seed in DEV) != dev:
            continue
        for trial in range(spec["repeats"]):
            yield seed, trial, root / f"s{seed}" / f"t{trial}"


def read(root, spec, table, dev=False):
    return pd.concat(
        [
            pd.read_csv(path / (table + ".csv")).assign(seed=s, trial=j)
            for s, j, path in panels(root, spec, dev)
        ],
        ignore_index=True,
    )


def means(frame, keys):
    return frame.groupby(keys, as_index=False).mean(numeric_only=True)


def select(root, spec):
    df = read(root, spec, "scores", True)
    df = df[df.kind == "known"]
    count = len(list(panels(root, spec, True))) * 17
    records = []
    for name, g in df.groupby("method"):
        table = (
            g.groupby("param")
            .agg(gain=("gain", "mean"), risk=("risk", "mean"), N=("target", "size"))
            .reset_index()
        )
        table = table[table.N == count]
        for cap in (0.015, 0.02, EPS, 0.035):
            ok = table[table.risk <= cap].sort_values(
                ["gain", "risk", "param"], ascending=[False, True, True]
            )
            records.append(
                dict(
                    method=name,
                    cap=cap,
                    feasible=len(ok) > 0,
                    param=ok.param.iloc[0] if len(ok) else np.nan,
                    min_risk=table.risk.min(),
                )
            )
    csv(root / "locked.csv", pd.DataFrame(records))


def inference(x):
    x = np.asarray(x)
    n = len(x)
    if not n:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, p=1.0, positive=0)
    boot = np.random.default_rng(519).choice(x, size=(10000, n)).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    p = np.mean(abs(signs @ x) >= abs(x.sum()) - 1e-12)
    return dict(n=n, mean=x.mean(), lo=lo, hi=hi, p=p, positive=int((x > 0).sum()))


def paired(folder, main, matched, coverage, online):
    stats = []
    differences = []

    def contrast(group, frame, col, a, b, metrics):
        for m in metrics:
            vals = frame.groupby(["seed", col])[m].mean().unstack()
            if a not in vals or b not in vals:
                continue
            x = (vals[a] - vals[b]).dropna()
            records = dict(group=group, a=a, b=b, metric=m)
            stats.append(dict(**records, **inference(x)))
            differences.extend(dict(**records, seed=k, value=v) for k, v in x.items())

    for tag, f in [("fixed", main), ("matched", matched)]:
        for other in ("row-shuffle", "row-uniform"):
            contrast("E1-" + tag, f, "method", "row-single", other, ["gain", "full"])
        for other in ("nash", "psd"):
            contrast("E3-" + tag, f, "method", "C", other, ["gain", "full"])
        for a, b in [
            ("A", "U1"),
            ("C", "U2"),
            ("C", "A"),
            ("U2", "U1"),
            ("C", "sp"),
            ("C", "C-rnr"),
            ("nash", "nash-rnr"),
        ]:
            contrast("secondary-" + tag, f, "method", a, b, ["gain", "full"])
    for src, g in coverage.groupby("source"):
        contrast(
            "E2-" + src,
            g[g.block == g.block.max()],
            "mode",
            "hybrid",
            "single",
            ["gap", "false_safe"],
        )
    q = online[(online.pool == "C") & (online.h == online.h.max())]
    contrast("E5", q, "mode", "lp", "static", ["reward"])
    d = pd.DataFrame(stats)
    d["holm"] = np.nan
    for _, g in d.groupby(["group", "metric"]):
        s = g.sort_values("p")
        d.loc[s.index, "holm"] = np.minimum(
            1, np.maximum.accumulate(s.p.to_numpy() * np.arange(len(s), 0, -1))
        )
    csv(folder / "tests.csv", d)
    csv(folder / "differences.csv", pd.DataFrame(differences))


def plot(folder, summary, coverage, online, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = [
        "#1967a3",
        "#008876",
        "#d55e00",
        "#66589a",
        "#d9a125",
        "#637687",
        "#b84f84",
        "#363e49",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    for ax, m, label in zip(
        axes,
        ["risk", "full", "exploit"],
        ["Audit loss", "Full-game loss", "Exploitability increase"],
    ):
        for name, color in zip(
            ["C", "nash", "psd", "C-rnr", "tree-rnr", "ox", "sp", "uniform"], colors
        ):
            g = summary[summary.method == name].sort_values("param")
            ax.plot(g[m], g.gain, "o-", ms=4, lw=1.5, color=color, label=name)
        ax.set_xlabel(label)
        ax.set_ylabel("Target gain")
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(folder / "frontiers.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, df, x, y, c in [
        (axes[0], rows[rows.method.str.startswith("row-")], "block", "gain", "method"),
        (axes[1], coverage[coverage.source == "row-single"], "block", "gap", "mode"),
        (axes[2], online[(online.pool == "C") & (online.h > 0)], "h", "reward", "mode"),
    ]:
        for (name, g), color in zip(df.groupby(c), colors):
            g = g.groupby(x)[y].mean()
            ax.plot(g.index, g.values, "o-", ms=2, label=name, color=color)
        ax.set_xlabel("Hands" if x == "h" else "Expansion block")
        ax.set_ylabel(y)
        ax.legend(frameon=False, fontsize=7, ncol=2)
        ax.grid(alpha=0.2)
    fig.savefig(folder / "mechanisms.png", dpi=200)
    plt.close(fig)


def report(root, spec):
    folder = root / "report"
    scores = read(root, spec, "scores")
    main = scores[scores.kind == "known"].copy()
    picks = pd.read_csv(root / "locked.csv")
    matched = main.merge(picks[picks.feasible], on=["method", "param"])
    keys = ["method", "param"]
    metrics = [
        "gain",
        "risk",
        "independent",
        "exclude",
        "full",
        "over",
        "exploit",
        "tail",
        "vs_start",
        "exploit_vs_start",
        "post_board",
        "misspecified",
    ]

    def stats(df, cols):
        return df.groupby(cols)[metrics].mean().reset_index()

    summary = stats(main, keys)
    summary["observations"] = main.groupby(keys).size().to_numpy()
    csv(folder / "scores.csv", scores)
    csv(folder / "frontiers.csv", summary)
    csv(folder / "matched.csv", stats(matched, ["cap", *keys]))
    csv(folder / "calibrated.csv", stats(scores[scores.kind == "cal"], keys))
    main["family"] = np.select(
        [main.target == 0, main.target % 2 == 1], ["uniform", "rule"], default="ppo"
    )
    by_class = stats(main, [*keys, "family"])
    csv(folder / "equal_family.csv", stats(by_class, keys))
    fixed = main[
        (main.param == 0)
        | (main.param == EPS)
        | ((main.param == 0.5) & main.method.str.endswith("-rnr"))
    ]
    csv(folder / "fixed.csv", stats(fixed, keys))
    rows = read(root, spec, "rows")
    coverage = read(root, spec, "coverage")
    online = means(
        read(root, spec, "matches"), ["seed", "trial", "pool", "mode", "family", "h"]
    )
    for name, df in [
        ("rows", rows),
        ("coverage", coverage),
        ("online", online),
        ("head", read(root, spec, "head")),
        ("stress", read(root, spec, "stress")),
    ]:
        csv(folder / (name + ".csv"), df)
    records = []
    infeasible = []
    for s, j, path in panels(root, spec, False):
        ledger = store.read(path / "expansion" / "summary.json")
        w = ledger["warm_steps"]
        for name, steps in ledger["additional_steps"].items():
            records.append(dict(seed=s, trial=j, method=name, steps=steps, warm=w))
        for name in ("nfsp", "mccfr", "sp"):
            steps = (
                store.read(path / f"{name}.json")["steps"]
                if name != "sp"
                else store.read(
                    path / "selfplay" / f"{spec['warm'] + spec['blocks'] - 1:03}.json"
                )["total"]
            )
            records.append(dict(seed=s, trial=j, method=name, steps=steps, warm=0))
        infeasible.extend(
            dict(seed=s, trial=j, **x) for x in store.read(path / "infeasible.json")
        )
    csv(folder / "training_steps.csv", pd.DataFrame(records))
    csv(
        folder / "infeasible.csv",
        pd.DataFrame(infeasible, columns=["seed", "trial", "method", "bank", "eps"]),
    )
    paired(folder, fixed, matched[matched.cap == EPS], coverage, online)
    plot(folder, summary, coverage, online, rows)
    label = "流程测试，不能用于论文结论" if spec["smoke"] else "正式盲测"
    lines = [
        f"# Leduc {label}",
        "",
        f"独立热启动 {main.seed.nunique()} 个，每个重复 {spec['repeats']} 次。收益与退化均相对各自的 {spec['warm']} 轮基准，单位为单手筹码除以 13。",
        "",
        "下表采用固定参数。平均退化和超过 0.025 的比例均按完整博弈计算。",
        "",
        "|方法|目标增益|审核退化|完整退化|超限占比|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in stats(fixed, keys).itertuples():
        lines.append(
            f"|{r.method}|{r.gain:.5f}|{r.risk:.5f}|{r.full:.5f}|{r.over:.1%}|"
        )
    lines += [
        "",
        "![风险收益](frontiers.png)",
        "![机制](mechanisms.png)",
        "",
        "验证集选参见 ../locked.csv，配对区间见 tests.csv，逐种子结果见 differences.csv。快照 LP 的不可行情况见 infeasible.csv。完整博弈 RNR 和 OX 只作能力参照。",
    ]
    write_text(folder / "报告.md", "\n".join(lines))
