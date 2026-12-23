"""Produce paired tables and risk-versus-return plots after all panels finish."""

from pathlib import Path
import numpy as np
import pandas as pd
from dace.checkpoints import read
from dace.experiment import write_text
from experiments.paired import csv

LABELS = {
    "C": "DACE-C",
    "RNR_pool": "种群 RNR",
    "OX": "OX-Search",
    "RNR_tree": "完整博弈 RNR",
}
COLORS = ["#1468a8", "#ce560f", "#008174", "#7b679b"]
METRICS = ["gain", "risk", "over", "full_risk", "full_over", "exploit_increase"]
LINK = "https://proceedings.mlr.press/v235/ge24b.html"


def draw(root, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8494a3",
            "axes.axisbelow": True,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8))
    fig.subplots_adjust(top=0.78, bottom=0.16, wspace=0.29)
    lo = min(summary.gain.min(), 0)
    hi = max(summary.gain.max(), 0.02)
    for ax, metric, title in zip(
        axes,
        ["risk", "full_risk", "exploit_increase"],
        ["(a)  共同审核对手", "(b)  完整博弈逐对手退化", "(c)  可利用度的变化"],
    ):
        ax.grid(color="#e1e6ec", lw=0.7)
        ax.set_title(title, loc="left")
        ax.set_ylim(lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.09)
        ax.set_xlabel(
            {
                "risk": "平均最大审核退化",
                "full_risk": "平均最大退化",
                "exploit_increase": "相对冻结基准的可利用度增量",
            }[metric]
        )
        ax.axvline(
            0 if metric == "exploit_increase" else 0.025,
            ls="--",
            color="#a8694c",
            lw=1.1,
        )
        ax.scatter(0, 0, marker="*", color="#23384b", s=100, label="冻结基准", zorder=4)
        for (key, name), color, marker in zip(
            LABELS.items(), COLORS, ["o", "s", "D", "^"]
        ):
            curve = summary[summary.method == key].sort_values("param")
            ax.plot(
                curve[metric],
                curve.gain,
                marker=marker,
                c=color,
                lw=1.6,
                ms=5,
                label=name,
                ls="--" if key == "RNR_tree" else "-",
            )
            primary = curve[curve.primary]
            ax.scatter(
                primary[metric],
                primary.gain,
                facecolor="none",
                edgecolor=color,
                s=130,
                lw=1.3,
                zorder=5,
            )
        ax.locator_params(axis="x", nbins=5)
    axes[0].set_ylabel("相对冻结基准的平均目标收益增量")
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=5, loc="upper center", frameon=False
    )
    for ext in ("png", "pdf"):
        fig.savefig(root / ("comparison." + ext), bbox_inches="tight", dpi=200)
    plt.close(fig)


def attribution(root, panels):
    """Post-freeze diagnostic only. Do not change solutions or the test bank."""
    from dace.engine import Game
    from experiments.robust import LeducForm

    form = LeducForm(Game("leduc_poker"))
    rows = []
    for panel in panels:
        with np.load(root / panel / "frozen.npz") as d:
            anchor, bp, targets = d["base"], d["blueprint"], d["targets"]
            (x,) = d["plans"][d["method"] == "OX"]
            target_values = (form.A @ targets.T).T
            bp_gain = target_values @ (bp - anchor)
            refinement = ((x - bp) * target_values).sum(axis=1)
            margin = form.H @ (form.values(x) - form.values(bp))
            protected = (targets[:, form.pre] * margin.T).sum(axis=1)
            assert margin.min() >= -1e-7
            assert np.allclose(x[:, form.early], bp[form.early], atol=1e-8)
            rows.append(
                pd.DataFrame(
                    dict(
                        panel=panel,
                        target=np.arange(len(x)),
                        blueprint_gain=bp_gain,
                        refinement_gain=refinement,
                        ox_gain=bp_gain + refinement,
                        weighted_margin=protected,
                    )
                )
            )
    table = pd.concat(rows)
    csv(root / "ox_breakdown.csv", table)
    return table


def make_report(root):
    panels = pd.read_csv(root / "by_panel.csv")
    summary = pd.read_csv(root / "summary.csv")
    primary = summary.query("primary").set_index("method")
    pairs = []
    by_seed = []
    for method in list(LABELS)[1:]:
        wide = panels.query("primary").set_index(["panel", "method"])
        diff = wide.xs("C", level=1)[METRICS] - wide.xs(method, level=1)[METRICS]
        diff["seed"] = diff.index.str.split("_").str[0]
        per_seed = diff.groupby("seed").mean()
        by_seed.append(per_seed.assign(contrast="C-" + method).reset_index())
        pairs.append(
            dict(
                contrast="C-" + method,
                **per_seed.mean().to_dict(),
                gain_wins=int((diff.gain > 0).sum()),
                risk_wins=int((diff.risk < 0).sum()),
                both=int(((diff.gain > 0) & (diff.risk < 0)).sum()),
            )
        )
    csv(root / "paired.csv", pd.DataFrame(pairs))
    csv(root / "paired_seed.csv", pd.concat(by_seed))
    costs = []
    for panel in panels.panel.unique():
        folder = root / panel
        training = read(folder / "trained.json")
        timing = read(folder / "solve_seconds.json")
        costs.append(
            dict(
                panel=panel,
                **training,
                cap=training["expansion_hands"] + training["unused"],
                **{k + "_seconds": v for k, v in timing.items()},
            )
        )
    csv(root / "costs.csv", pd.DataFrame(costs))
    parts = attribution(root, panels.panel.unique())
    assert abs(parts.ox_gain.mean() - primary.loc["OX", "gain"]) < 1e-7
    draw(root, summary)
    lines = [
        "# DACE-C、受限纳什响应与 OX-Search 的配对比较",
        "",
        f"Leduc，{len(costs)} 组配对，每组 17 个已知目标。"
        "完整博弈 RNR 不用 PPO，单列为参考。训练预算见 [开销表](costs.csv)。",
        "",
        "![收益与风险](comparison.png)",
        "",
        "图中越靠左上越好。圆环标出预设比较点。前两幅虚线表示 0.025，第三幅为相对百轮基准的零变化线。连线按各方法自身参数排列，不能把 RNR 的概率当成 DACE 的风险预算。",
        "",
        "| 方法 | 目标增量 | 平均审核退化 | 审核超限 | 完整博弈退化 | 完整博弈超限 | 可利用度变化 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, name in LABELS.items():
        r = primary.loc[method]
        lines.append(
            f"| {name} | {r.gain:.6f} | {r.risk:.6f} | {r.over:.2%} | {r.full_risk:.6f} | {r.full_over:.2%} | {r.exploit_increase:+.6f} |"
        )
    lines.extend(
        [
            "",
            "## 预设点的配对差异",
            "",
            "C 取 0.025，RNR 信任目标的概率取 0.5，OX 直接求论文的约束最优解。固定参数点的风险不一定相等。",
            "",
        ]
    )
    for pair in pairs:
        name = LABELS[pair["contrast"][2:]]
        lines.append(
            f"- C 减{name}，收益差 {pair['gain']:+.6f}，审核退化差 {pair['risk']:+.6f}。"
            f"{len(costs)} 次配对中有 {pair['both']} 次 C 收益更高且审核退化更低。"
        )
    if root.name != "smoke":
        lines.extend(
            [
                "",
                "## 审核退化接近时的比较（事后分析）",
                "",
                "这组补充比较从扫描结果中取相近的实测审核退化，未重训、未插值。0.35 是看过结果后选取的示例。各方法仅在总体均值上接近，单次配对内的风险可能不同。",
                "",
                "| 方法与参数 | 目标增量 | 审核退化 | 审核超限 | 完整博弈退化 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        grid = summary.set_index(["method", "param"])
        for m, p in [("C", 0.025), ("RNR_pool", 0.35), ("RNR_tree", 0.35)]:
            point = grid.loc[(m, p)]
            lines.append(
                f"| {LABELS[m]} {p:g} | {point.gain:.6f} | {point.risk:.6f} | {point.over:.2%} | {point.full_risk:.6f} |"
            )
        panel_grid = panels.set_index(["method", "param", "panel"]).sort_index()
        a = panel_grid.loc["C", 0.025]
        b = panel_grid.loc["RNR_pool", 0.35]
        c = panel_grid.loc["RNR_tree", 0.35]
        lines.extend(
            [
                "",
                f"C 比种群 RNR 的平均审核退化高 {a.risk.mean() - b.risk.mean():.6f}，"
                f"目标收益增量高 {a.gain.mean() / b.gain.mean() - 1:.2%}，{len(a)} 次配对中有 {int((a.gain > b.gain).sum())} 次收益更高。"
                f"完整博弈 RNR 在 {int((c.gain > a.gain).sum())} 次配对中收益高于 C，且求解时额外使用完整博弈树。"
                "完整博弈退化列显示，这几个点在全部可能对手上的风险并不相等。",
            ]
        )
    lines.extend(
        [
            "",
            "## OX 目标收益的来源",
            "",
            f"从百轮基准换成第 151 轮纳什混合，目标收益变化 {parts.blueprint_gain.mean():+.6f}。"
            f"OX 再调整公共牌后的策略，变化 {parts.refinement_gain.mean():+.6f}，"
            f"其中 {int((parts.refinement_gain > 0).sum())}/{len(parts)} 个解提高了目标收益。"
            f"对手按目标打法进入子博弈、随后最优反制时，己方平均改善 {parts.weighted_margin.mean():+.6f}。"
            "这个量与对手全程沿用目标打法时的实际改善可以不同。见 [逐目标分解](ox_breakdown.csv)。",
            "",
            "## 如何理解安全指标",
            "",
            "审核退化对同一目标解取共同审核库中的最大相对损失。完整博弈退化把对手范围扩大到全部可行策略。可利用度变化先对基准和当前策略分别求最坏收益，再相减。三列均为目标均值。所有收益均除以 13。",
            "",
            f"[OX-Search]({LINK}) 约束的是相对其自身起始策略的可利用度。这里起始策略是第 151 轮纳什混合，"
            f"OX 相对它的平均可利用度变化为 {primary.loc['OX', 'vs_blueprint']:+.6f}。主表使用共同的第 100 轮基准。",
            "",
            "完整博弈计算不参与 C 的训练和调参。OX 和完整博弈 RNR 在求解时可以访问博弈树和目标策略。"
            "这是已知目标的比较，未包含在线对手识别误差。独立热启动共四套，每套两次扩张，各目标解不相互独立。",
            "",
            "[全部参数](summary.csv) · [逐组结果](by_panel.csv) · [配对差异](paired.csv) · [分种子差异](paired_seed.csv) · [矢量图](comparison.pdf)",
        ]
    )
    if root.name == "smoke":
        lines.insert(1, "**仅供检查代码，非正式结果。**")
    write_text(root / "report.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    make_report(Path("outputs_external/long"))
