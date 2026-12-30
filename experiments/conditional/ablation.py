"""Matched Switch controls. Only original training logs determine the mass schedule."""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from dace.checkpoints import read
from experiments.paired import csv
from . import run
from .expand import SWITCH_CONTROLS, train

ARMS = ("switch", *SWITCH_CONTROLS)
METRICS = ["gain", "full", "audit", "exploit", "post_board"]


def panels(spec):
    for trial in range(spec["repeats"]):
        for seed in spec["seeds"]:
            yield seed, trial, Path(f"s{seed}") / f"t{trial}"


def jobs(spec):
    graph = {}
    for s, t, _ in panels(spec):
        for name in SWITCH_CONTROLS:
            graph[name, s, t] = []
        graph["evaluate", s, t] = [(a, s, t) for a in SWITCH_CONTROLS]
    graph["primary", 0, 0] = [j for j in graph if j[0] == "evaluate"]
    for s, t, _ in panels(spec):
        graph["online", s, t] = [("evaluate", s, t)]
    graph["report", 0, 0] = [j for j in graph if j[0] in ("primary", "online")]
    return graph


def validate_source(source, spec):
    if yaml.safe_load((source / "config_resolved.yaml").read_text()) != spec:
        raise ValueError("Original experimental protocol differs")
    for s, t, panel in panels(spec):
        for stage in ("switch", "evaluate", "online"):
            if not read(source / "receipts" / f"{stage}_{s}_{t}.json")["complete"]:
                raise ValueError(f"Missing original stage {panel} {stage}")
        d = source / panel / "expansion" / "switch"
        if (
            read(d / "summary.json")["total"]
            != 2 * (spec["warm"] + spec["blocks"]) * spec["steps"]
        ):
            raise ValueError(f"Budget mismatch: {panel}")
        for i in range(spec["blocks"]):
            row = read(d / f"{i:03}_row.json")
            if row["block"] != i or row["segments"][0]["steps"] != spec["steps"]:
                raise ValueError(f"Invalid original block: {panel} {i}")


def primary(root, spec):
    scores, allocation = [], []
    for seed, trial, panel in panels(spec):
        for base, arms in [
            (Path(spec["source"]), ("switch",)),
            (root, SWITCH_CONTROLS),
        ]:
            d = base / panel
            raw = pd.read_csv(d / "scores.csv")
            data = raw[
                raw.method.isin(arms)
                & (raw.solver == "board")
                & (raw.param == spec["beta"])
            ]
            if not (data.seed.eq(seed) & data.trial.eq(trial)).all():
                raise ValueError(panel)
            for arm in arms:
                part = data[data.method == arm]
                if (
                    sorted(part.target) != list(range(17))
                    or not np.isfinite(part[METRICS]).all().all()
                ):
                    raise ValueError(f"Incomplete primary panel: {panel} {arm}")
                scores.append(part)
                exp = d / "expansion" / arm
                for i in range(spec["blocks"]):
                    row = read(exp / f"{i:03}_row.json")
                    seg = row["segments"][0]
                    allocation.append(
                        dict(
                            seed=seed,
                            trial=trial,
                            method=arm,
                            block=i,
                            target=row["k"],
                            key=row["key"],
                            steps=seg["steps"],
                            p_target=seg["target"],
                            p_added=seg["stitched"],
                            uniform_fallback=row.get("uniform_fallback", False),
                        )
                    )
    folder = root / "report"
    log = pd.DataFrame(allocation)
    groups = log.groupby(["seed", "trial", "block"])
    if (groups[["target", "key", "steps"]].nunique() != 1).any().any():
        raise ValueError("Unpaired training blocks")
    probs = groups[["p_target", "p_added"]]
    if (probs.max() - probs.min()).abs().max().max() > 1e-10:
        raise ValueError("Group budgets differ")
    csv(folder / "allocation.csv", log)
    data = pd.concat(scores, ignore_index=True)
    data["over"] = data.full > spec["risk"] + 1e-8
    data["audit_over"] = data.audit > spec["risk"] + 1e-8
    csv(folder / "scores.csv", data)
    by = data.groupby(["method", "seed"])[METRICS + ["over", "audit_over"]].mean()
    csv(folder / "seeds.csv", by.reset_index())
    summary = by.groupby("method").mean()
    full = data.groupby("method").full
    summary["p95"] = full.quantile(0.95)
    summary["worst"] = full.max()
    summary["n"] = full.size()
    csv(folder / "summary.csv", summary.reset_index())
    paired = []
    for control in SWITCH_CONTROLS:
        diff = by.loc["switch"] - by.loc[control]
        diff["control"] = control
        diff["both_better"] = (diff.gain > 0) & (diff.full < 0)
        paired.append(diff.reset_index())
    csv(folder / "paired.csv", pd.concat(paired))


def report(root, spec, *, arms=ARMS):
    online = []
    for seed, trial, panel in panels(spec):
        baseline = None
        for arm in arms:
            base = Path(spec.get("source", root)) if arm == "switch" else root
            frame = pd.read_csv(base / panel / "online" / arm / "results.csv")
            ids = (
                frame.set_index(["mode", "h", "family", "opponent"]).sort_index().index
            )
            if baseline is None:
                baseline = ids
            expected = 2 * (1 if spec["smoke"] else 4) * 7 * 8
            if (
                not ids.is_unique
                or not ids.equals(baseline)
                or len(frame) != expected
                or not (
                    frame.seed.eq(seed) & frame.trial.eq(trial) & frame.method.eq(arm)
                ).all()
                or not np.isfinite(frame[["reward", "pressure"]]).all().all()
            ):
                raise ValueError(f"Unpaired online results: {panel} {arm}")
            online.append(frame)
    folder = root / "report"
    data = pd.concat(online, ignore_index=True)
    csv(folder / "online.csv", data)
    by = data.groupby(["seed", "mode", "h", "method"])[["reward", "pressure"]].mean()
    csv(folder / "online_seeds.csv", by.reset_index())
    csv(
        folder / "online_summary.csv",
        by.groupby(["method", "mode", "h"]).mean().reset_index(),
    )


def execute(root, spec, name, seed, trial):
    if name in SWITCH_CONTROLS:
        train(root, spec, name, seed, trial)
    elif name == "primary":
        primary(root, spec)
    elif name == "report":
        report(root, spec)
    else:
        run.execute(root, spec, name, seed, trial)


def main():
    args = run.arguments()
    if args.part != "all":
        raise ValueError("The Switch follow-up uses --part all")
    spec = run.protocol(args.smoke)
    source = run.ROOT / ("smoke" if args.smoke else "long")
    if not args.job:
        validate_source(source, spec)
    root = run.ROOT / ("switch_" + source.name)
    spec.update(
        source=str(source),
        controls=list(SWITCH_CONTROLS),
        mass_schedule="paired_switch_v1",
    )
    run.dispatch(
        args, root, spec, jobs(spec), execute, "experiments.conditional.ablation"
    )


if __name__ == "__main__":
    main()
