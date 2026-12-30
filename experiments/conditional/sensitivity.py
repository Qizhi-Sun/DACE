"""Paired study of LP guidance before and after a provisional population entry."""

import os

import numpy as np
import pandas as pd
from scipy.stats import t as student

from dace import checkpoints as ck
from dace.experiment import stream
from experiments.paired import csv
from experiments.study import setup
from . import pricing, run
from .expand import train
from .sampling import Samples
from .solver import refine


def protocol(smoke=False):
    spec = run.protocol(smoke)
    spec.update(
        seeds=[9941] if smoke else list(range(1401, 1406)),
        repeats=1,
        arms=[*pricing.RULES, "switch", "fixed_equal"],
        pricing_rules=list(pricing.RULES),
        switch_design={"switch": ["own", "dual"], "fixed_equal": ["fixed", "equal"]},
        budgets={"fixed": [0.5, 0.25, 0.25]},
        checkpoints=[0, 1, 2] if smoke else [0, 1, 5, 9, 17, 34, 51],
        selector="guarded",
    )
    return spec


def jobs(spec):
    warm = [("warm", s, 0) for s in spec["seeds"]]
    graph = {j: [] for j in warm}
    for arm in spec["arms"]:
        for j in warm:
            graph[arm, j[1], 0] = [j]
    for s in spec["seeds"]:
        graph["curves", s, 0] = [(a, s, 0) for a in spec["arms"]]
    graph["primary", 0, 0] = [("curves", s, 0) for s in spec["seeds"]]
    for s in spec["seeds"]:
        graph["online", s, 0] = [("curves", s, 0), *warm]
    graph["report", 0, 0] = [
        ("primary", 0, 0),
        *(("online", s, 0) for s in spec["seeds"]),
    ]
    return graph


def audit(row, spec):
    a, b = row["segments"]
    n, m = len(row["original_mu"]), len(row["original_nu"])
    if a["steps"] != spec["steps"] // 2 or b["steps"] != spec["steps"] - a["steps"]:
        raise ValueError("Unequal PPO budget")
    expected = pricing.broad(np.array(row["prior"]), n, m)
    np.testing.assert_allclose(a["probs"], expected)
    w = pricing.distribute(
        row["mode"],
        np.array(row["target_direction"]),
        np.array(row["original_mu"]),
        np.array(row["original_nu"]),
        row["key"],
    )
    np.testing.assert_allclose(b["probs"], w)
    for segment in (a, b):
        counts = np.array(segment["counts"])
        if counts.sum() <= 0 or counts[np.array(segment["probs"]) == 0].any():
            raise ValueError("Invalid opponent draws")
    return dict(
        block=row["block"] + 1,
        k=row["k"],
        arm=row["mode"],
        focal=row["focal"],
        mass=row["total_mass"],
        fallback=row["fallback"],
        pilot_gain=row["pilot_gain"],
        target=b["target"],
        temporary=b["stitched"],
        observed_target=sum(b["counts"][:17]) / sum(b["counts"]),
    )


def curves(root, spec, seed, trial):
    folder = root / f"s{seed}" / f"t{trial}"
    warm, t = setup.initial(root, seed, spec)
    batch = Samples(t.sim.game, spec["hands"], stream(seed, "conditional-eval", trial))
    contexts, prob = pricing.contexts(len(warm.T))
    policies, mixtures, checks, logs = {}, {}, {}, []
    for arm in spec["arms"]:
        S = warm.clone()
        src = folder / "expansion" / arm
        for block in range(spec["blocks"] + 1):
            if block:
                for role in ("row", "column"):
                    r = ck.read(src / f"{block - 1:03}_{role}.json")
                    tag = (r["key"], r["k"])
                    if (
                        checks.setdefault((block, role), tag) != tag
                        or sum(a["steps"] for a in r["segments"]) != spec["steps"]
                    ):
                        raise ValueError("Unpaired block")
                    if role == "row" and arm in pricing.RULES:
                        logs.append(audit(r, spec))
                        if block == 1:
                            for key in ("mass", "pilot_gain", "prior"):
                                np.testing.assert_allclose(
                                    r[key], checks.setdefault(key, r[key]), atol=1e-7
                                )
                    S.apply(src, r)
            if block not in spec["checkpoints"]:
                continue
            model, _, _ = refine(S, batch, spec)
            X, _, _, values = model.batch(S.R @ contexts.T)
            mixtures[arm, block] = (X, values)
            ck.save_matrices(
                folder / "frozen" / arm / f"{block}.npz", dict(x=X, objective=values)
            )
        ck.save_matrices(
            folder / "solver" / f"{arm}.npz", dict(loss=model.loss, extra=model.extra)
        )
        policies[arm] = S.P
    csv(folder / "allocation.csv", pd.DataFrame(logs).assign(seed=seed))

    # No full-game scoring until every checkpoint's decisions have been frozen.
    from experiments.robust import LeducForm

    form = LeducForm(t.sim.game)
    base = warm.p @ form.plans(0, warm.P)
    floor = form.values(base)[0, 0]
    rewards = form.A @ form.plans(1, warm.T).T
    records = []
    for arm, P in policies.items():
        plans = form.plans(0, P)
        for block in spec["checkpoints"]:
            X, values = mixtures[arm, block]
            V = X @ plans[: X.shape[1]]
            scores = dict(
                objective=values,
                reward=((V @ rewards) * contexts).sum(1),
                gain=(((V - base) @ rewards) * contexts).sum(1),
                exploit=floor - form.values(V)[0],
                full=-form.values(V - base)[0],
            )
            n = len(warm.T)
            for kind, sl in (
                ("unknown", slice(1)),
                ("partial", slice(1, n + 1)),
                ("known", slice(n + 1, None)),
                ("overall", slice(None)),
            ):
                records.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        block=block,
                        kind=kind,
                        **{
                            k: np.average(v[sl], weights=prob[sl])
                            for k, v in scores.items()
                        },
                    )
                )
    csv(folder / "curves.csv", pd.DataFrame(records))


def online(root, spec, seed, trial):
    from experiments.study.online import models_for
    from .replay import replay

    folder = root / f"s{seed}" / f"t{trial}" / "online"
    warm, t = setup.initial(root, seed, spec)
    for arm in spec["arms"]:
        dst = folder / arm
        dst.mkdir(parents=True, exist_ok=True)
        if (dst / "matches.csv").exists():
            continue
        state = train(root, spec, arm, seed, trial, read=True, initial_state=(warm, t))
        models_for(dst, state, t, stream(seed, "conditional-online", trial), seed)
        scores = replay(
            root,
            seed,
            trial,
            arm,
            spec["selector"],
            os.getenv("DACE_ACCELERATOR", "cpu"),
        )
        csv(dst / "matches.csv", scores)


def paired(data, groups, metrics):
    """A seed, not a hand or an opponent, is one independent observation."""
    rows = []
    for labels, g in data.groupby(groups):
        for metric in metrics:
            table = g.pivot(index="seed", columns="arm", values=metric)
            if table.isna().any().any():
                raise ValueError("Incomplete pairs")
            for arm in table.drop(columns="priced"):
                d = table["priced"] - table[arm]
                margin = (
                    student.ppf(0.975, len(d) - 1) * d.sem() if len(d) > 1 else np.nan
                )
                rows.append(
                    dict(
                        **dict(zip(groups, labels)),
                        metric=metric,
                        control=arm,
                        priced=table["priced"].mean(),
                        reference=table[arm].mean(),
                        difference=d.mean(),
                        low=d.mean() - margin,
                        high=d.mean() + margin,
                        positive=int((d > 0).sum()),
                        n=len(d),
                    )
                )
    return pd.DataFrame(rows)


def summarize(root, spec, online_scores):
    folders = [root / f"s{s}" / "t0" for s in spec["seeds"]]
    if online_scores:
        data = pd.concat(
            pd.read_csv(p / "online" / a / "matches.csv")
            for p in folders
            for a in spec["arms"]
        )
        csv(root / "online.csv", data)
        data["group"] = data.family.where(
            data.family.isin(["target", "cross"]), "unseen"
        )
        means = data.groupby(["seed", "arm", "group"], as_index=False)[
            ["observed", "expected", "full", "exploit"]
        ].mean()
        pieces = []
        for label, metrics in (
            ("target", ["observed", "expected", "full", "exploit"]),
            ("cross", ["observed", "expected"]),
            ("unseen", ["observed"]),
        ):
            group = means[means.group == label]
            if not group.empty:
                pieces.append(paired(group, ["group"], metrics))
        csv(root / "online_pairs.csv", pd.concat(pieces))
    else:
        data = pd.concat(pd.read_csv(p / "curves.csv") for p in folders)
        csv(root / "curves.csv", data)
        csv(
            root / "allocation.csv",
            pd.concat(pd.read_csv(p / "allocation.csv") for p in folders),
        )
        csv(
            root / "primary.csv",
            paired(
                data,
                ["block", "kind"],
                ["reward", "gain", "full", "exploit", "objective"],
            ),
        )


def execute(root, spec, name, seed, trial):
    if name == "warm":
        setup.warm(root, seed, spec, 0)
    elif name in spec["arms"]:
        train(root, spec, name, seed, trial)
    elif name == "curves":
        curves(root, spec, seed, trial)
    elif name == "online":
        online(root, spec, seed, trial)
    else:
        summarize(root, spec, name == "report")


if __name__ == "__main__":
    args = run.arguments()
    spec = protocol(args.smoke)
    root = run.ROOT / ("sensitivity_smoke" if args.smoke else "sensitivity_long")
    run.dispatch(
        args, root, spec, jobs(spec), execute, "experiments.conditional.sensitivity"
    )
