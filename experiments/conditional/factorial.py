"""Switch budget and within-class allocation, paired on fresh held-out seeds."""

import numpy as np
import pandas as pd

from dace import checkpoints as ck
from dace.experiment import stream
from experiments.paired import csv
from experiments.study import setup
from . import ablation, run
from .expand import train, rotated_block, switch_weights

# A-D form a 2 x 2 design. Only E and F can read arm A's training schedule.
DESIGN = {
    "switch": ["own", "dual"],
    "own_equal": ["own", "equal"],
    "fixed_dual": ["fixed", "dual"],
    "fixed_equal": ["fixed", "equal"],
    "copy_equal": ["copy", "equal"],
    "rotate_equal": ["rotate", "equal"],
    "calibrated_equal": ["calibrated", "equal"],
    "fixed_shuffle": ["fixed", "shuffle"],
}
A, B, C, D, E, F, G, H = DESIGN
CONTRASTS = {
    "total": (A, D),
    "own_budget_equal": (B, D),
    "own_budget_dual": (A, C),
    "own_identity": (A, B),
    "fixed_identity": (C, D),
    "copied_budget": (E, D),
    "timing": (E, F),
    "copy_vs_own": (E, B),
    "legacy": (A, E),
    "vs_calibrated": (A, G),
    "copy_vs_calibrated": (E, G),
    "own_vs_calibrated": (B, G),
    "fixed_permutation": (C, H),
}


def protocol(smoke=False):
    spec = run.protocol(smoke)
    spec.update(
        seeds=[9931] if smoke else list(range(1301, 1306)),
        arms=list(DESIGN),
        controls=list(DESIGN),
        switch_design=DESIGN,
        budgets={"fixed": [0.50, 0.25, 0.25], "calibrated": [0.6261, 0.0609, 0.3130]},
        version=2,
    )
    return spec


def jobs(spec):
    graph = {("warm", seed, 0): [] for seed in spec["seeds"]}
    for seed, trial, _ in ablation.panels(spec):
        for arm, (rule, _) in DESIGN.items():
            deps = [("warm", seed, 0)]
            if rule in ("copy", "rotate"):
                deps.append((A, seed, trial))
            graph[arm, seed, trial] = deps
        graph["curves", seed, trial] = [(a, seed, trial) for a in DESIGN]
        graph["online", seed, trial] = [("curves", seed, trial)]
    graph["primary", 0, 0] = [j for j in graph if j[0] == "curves"]
    graph["report", 0, 0] = [("primary", 0, 0)] + [j for j in graph if j[0] == "online"]
    return graph


def check_allocation(spec, arm, row, reference):
    """Audit planned probabilities and observed hand counts before scoring."""
    i = row["block"]
    rule, within = DESIGN[arm]
    (segment,) = row["segments"]
    mu, nu = (np.asarray(row[k]) for k in ("original_mu", "original_nu"))
    w = np.asarray(row["weights"])
    counts = np.asarray(row["opponent_counts"])
    if (
        segment["steps"] != spec["steps"]
        or len(mu) != row["shape"][1]
        or len(nu) != spec["rounds"] * 17
        or len(w) != 1 + len(mu) + len(nu)
        or counts.shape != w.shape
        or np.any(counts < 0)
        or counts.sum() <= 0
        or counts[w == 0].any()
        or not np.isfinite(w).all()
    ):
        raise ValueError(f"Bad training record {arm} {i}")
    origin = None
    if rule in ("copy", "rotate"):
        origin = i if rule == "copy" else rotated_block(i, spec["blocks"])
        budget = reference[origin]
    else:
        budget = None if rule == "own" else spec["budgets"][rule]
    if row["reference_block"] != origin:
        raise ValueError("Unexpected reference")
    expected = switch_weights(mu, nu, within, stream(row["key"], "perm"), budget)
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e-10)
    q = 1 + len(mu)
    probs = [w[0], w[1:q].sum(), w[q:].sum()]
    np.testing.assert_allclose(
        [probs[0], probs[2]],
        [segment["target"], segment["stitched"]],
        atol=1e-10,
        rtol=0,
    )
    if budget is not None:
        np.testing.assert_allclose(probs, budget, atol=1e-10, rtol=0)
    return probs, [counts[0], counts[1:q].sum(), counts[q:].sum()]


def curves(root, spec, seed, trial):
    """Reconstruct each prefix with its own opponents, then score frozen decisions."""
    from experiments.robust import LeducForm
    from .sampling import Samples
    from .solver import refine

    folder = root / f"s{seed}" / f"t{trial}"
    warm, t = setup.initial(root, seed, spec)
    batch = Samples(t.sim.game, spec["hands"], stream(seed, "conditional-eval", trial))
    allocations, decisions, reference, keys = [], [], [], []
    for arm in DESIGN:
        S = warm.clone()
        src = folder / "expansion" / arm
        frozen = []
        for n in range(spec["blocks"] + 1):
            k = -1
            if n:
                i = n - 1
                row = ck.read(src / f"{i:03}_row.json")
                col = ck.read(src / f"{i:03}_column.json")
                k = row["k"]
                if arm == A:
                    keys.append((k, row["key"], col["key"]))
                if (
                    row["mode"] != arm
                    or (k, row["key"], col["key"]) != keys[i]
                    or col["k"] != k
                    or sum(x["steps"] for x in col["segments"]) != spec["steps"]
                ):
                    raise ValueError("Unpaired blocks or budgets")
                for role, rec in (("row", row), ("column", col)):
                    if (
                        rec["block"] != i
                        or rec["role"] != role
                        or list(S.M.shape) != rec["shape"]
                    ):
                        raise ValueError("Invalid prefix")
                    S.apply(src, rec)
                probs, counts = check_allocation(spec, arm, row, reference)
                if arm == A:
                    reference.append(probs)
                allocations.append(
                    dict(
                        seed=seed,
                        trial=trial,
                        method=arm,
                        block=n,
                        target=k,
                        p_target=probs[0],
                        p_long=probs[1],
                        p_added=probs[2],
                        n_target=counts[0],
                        n_long=counts[1],
                        n_added=counts[2],
                        fallback=row["uniform_fallback"],
                        source_block=(
                            row["reference_block"] + 1
                            if row["reference_block"] is not None
                            else None
                        ),
                    )
                )
            model, result, _ = refine(S, batch, spec)
            frozen.append((k, result[0]))
        ck.save_matrices(
            folder / "solver" / f"{arm}.npz", dict(loss=model.loss, extra=model.extra)
        )
        ck.save_matrices(
            folder / "solver" / f"{arm}_prefix.npz",
            {str(i): x for i, (_, x) in enumerate(frozen)},
        )
        decisions.append((arm, S.P, frozen))
    # No exact game object is constructed until all allocations and mixtures are frozen.
    form = LeducForm(t.sim.game)
    base = warm.p @ form.plans(0, warm.P)
    floor = form.values(base)[0, 0]
    R = form.A @ form.plans(1, warm.T).T
    scores = []
    for arm, pop, frozen in decisions:
        plans = form.plans(0, pop)
        for n, (k, x) in enumerate(frozen):
            V = x @ plans[: x.shape[1]]
            gain = ((V - base) @ R).diagonal()
            exploit = floor - form.values(V)[0]
            full = -form.values(V - base)[0]
            if (exploit > full + 1e-6).any():
                raise ArithmeticError("Inconsistent risk")
            for j in range(len(gain)):
                scores.append((seed, trial, arm, n, k, j, gain[j], exploit[j], full[j]))
    csv(folder / "allocation.csv", pd.DataFrame(allocations))
    csv(
        folder / "curves.csv",
        pd.DataFrame(
            scores, columns="seed trial method block k target gain exploit full".split()
        ),
    )


def comparisons(folder, name, frame):
    """Each row of frame is one seed and method. Larger risk differences are worse."""
    from scipy.stats import t

    p = {a: frame.xs(a, level="method") for a in DESIGN}
    if not frame.index.is_unique or not all(
        x.index.equals(p[A].index) for x in p.values()
    ):
        raise ValueError("Paired comparison requires identical panels")
    pairs = {label: p[left] - p[right] for label, (left, right) in CONTRASTS.items()}
    pairs["interaction"] = (p[A] - p[B]) - (p[C] - p[D])
    # Positive = the copied schedule made the paired absolute gap smaller.
    copied_gap = (p[A] - p[E]).abs()
    for label, arm in (("fixed", D), ("rotated", F), ("own", B), ("calibrated", G)):
        pairs[f"closer_than_{label}"] = (p[A] - p[arm]).abs() - copied_gap
    data = pd.concat(pairs, names=["contrast"]).reset_index()
    csv(folder / f"{name}_paired.csv", data)
    levels = ["contrast"] + [
        col for col in frame.index.names if col not in ("method", "seed")
    ]
    group = data.groupby(levels)
    stats = group[list(frame.columns)].agg(["mean", "std", "median"])
    stats.columns = ["_".join(i) for i in stats.columns]
    stats["n"] = group.size()
    for col in frame.columns:
        stats[f"{col}_positive"] = group[col].agg(lambda a: int((a > 0).sum()))
        if stats.n.min() > 1:
            half = t.ppf(0.975, stats.n - 1) * stats[f"{col}_std"] / np.sqrt(stats.n)
            stats[f"{col}_low"] = stats[f"{col}_mean"] - half
            stats[f"{col}_high"] = stats[f"{col}_mean"] + half
    csv(folder / f"{name}_contrasts.csv", stats.reset_index())


def primary(root, spec):
    folder = root / "report"
    dirs = [root / p for _, _, p in ablation.panels(spec)]
    data = pd.concat([pd.read_csv(d / "curves.csv") for d in dirs], ignore_index=True)
    alloc = pd.concat(
        [pd.read_csv(d / "allocation.csv") for d in dirs], ignore_index=True
    )
    ids = ["seed", "trial", "method", "target"]
    metrics = ["gain", "exploit", "full"]
    expected = len(dirs) * len(DESIGN)
    if (
        len(data) != expected * (spec["blocks"] + 1) * 17
        or len(alloc) != expected * spec["blocks"]
        or data.duplicated(ids + ["block"]).any()
        or not np.isfinite(data[metrics]).all().all()
    ):
        raise ValueError("Incomplete trajectory")
    start = data[data.block == 0].groupby(["seed", "trial", "target"])[metrics]
    if (start.max() - start.min()).abs().max().max() > 1e-8:
        raise ValueError("Unequal starts")
    data = data.sort_values(ids + ["block"])
    change = data.groupby(ids).gain.diff()
    data["current_gain"] = change.where(data.target == data.k, 0.0)
    data["other_gain"] = change.where(data.target != data.k, 0.0)
    data["over"] = data.exploit > spec["risk"]
    cols = metrics + ["over"]
    csv(folder / "allocation.csv", alloc)
    csv(folder / "curves.csv", data)
    means = data.groupby(["seed", "method", "block"])[cols].mean()
    csv(folder / "seeds.csv", means.reset_index())
    csv(folder / "means.csv", means.groupby(["method", "block"]).mean().reset_index())
    views = {
        "endpoint": means.xs(spec["blocks"], level="block"),
        "all": means.loc[means.index.get_level_values("block") > 0]
        .groupby(["seed", "method"])
        .mean(),
    }
    for i in range(0, spec["blocks"], 17):
        mask = (means.index.get_level_values("block") - 1) // 17 == i // 17
        views[f"round_{i // 17 + 1}"] = (
            means.loc[mask].groupby(["seed", "method"]).mean()
        )
    comparisons(folder, "offline", pd.concat(views, names=["window"]))
    decomposition = data.groupby(["seed", "method"])[
        ["current_gain", "other_gain"]
    ].sum() / (17 * spec["repeats"])
    np.testing.assert_allclose(
        decomposition.sum(axis=1),
        views["endpoint"].gain - means.xs(0, level="block").gain,
        atol=1e-9,
    )
    csv(folder / "decomposition.csv", decomposition.reset_index())


def execute(root, spec, name, seed, trial):
    if name in DESIGN:
        train(root, spec, name, seed, trial)
    elif name == "curves":
        curves(root, spec, seed, trial)
    elif name == "primary":
        primary(root, spec)
    elif name == "report":
        ablation.report(root, spec, arms=DESIGN)
        folder = root / "report"
        df = pd.read_csv(folder / "online_seeds.csv")
        comparisons(
            folder, "online", df.set_index(["seed", "method", "mode", "h"])[["reward"]]
        )
    else:
        run.execute(root, spec, name, seed, trial)


def main():
    args = run.arguments()
    spec = protocol(args.smoke)
    root = run.ROOT / ("factorial_smoke" if args.smoke else "factorial_long")
    run.dispatch(
        args, root, spec, jobs(spec), execute, "experiments.conditional.factorial"
    )


if __name__ == "__main__":
    main()
