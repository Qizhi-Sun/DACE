"""Long, paired expansion study with a fixed 1:1 target/risk split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dace import checkpoints as store
from dace.experiment import config, file_hash, json_file, lock, locked_config, stream
from experiments.ablation import BASE, BUDGET, FIXED_ARMS, SEEDS, train_blocks
from experiments.paired import SCALE, GRID, csv, frozen_scores, score_blocks

ROOT = Path("outputs_fixed_share")
TRIALS = 5
ROUNDS = 6


def target_order(run_seed, rounds):
    rng = np.random.default_rng(stream(run_seed, "order"))
    return [int(k) for _ in range(rounds) for k in rng.permutation(17)]


def source_signature(seed):
    src = BASE / str(seed)
    snap = src / "checkpoints/0100.json"
    s = store.read(snap)
    if (len(s["P"]), len(s["Q"]), len(s["T"])) != (101, 101, 17):
        raise ValueError("Expected a warm100 snapshot with 17 targets")
    _, _, attacks = frozen_scores(seed)
    paths = [snap, src / s["matrices"], src / "config_resolved.yaml", *attacks]
    paths.extend(SCALE / "review/targets" / f"s{seed}_t{k}.npz" for k in range(17))
    return store.fingerprint([(str(p), file_hash(p)) for p in paths])


def protocol(smoke):
    seeds = SEEDS[:1] if smoke else SEEDS
    trials = 1 if smoke else TRIALS
    runs = []
    for trial in range(trials):
        for seed in seeds:
            key = stream(seed, "fixed-share-v1", trial)
            order = target_order(key, ROUNDS)
            runs.append(dict(seed=seed, trial=trial, key=key, order=order[:2] if smoke else order))
    return dict(
        protocol="fixed-share-v1",
        arms=list(FIXED_ARMS),
        runs=runs,
        target_probability=0.5,
        exclude_duplicate_uniform=True,
        blocks=2 if smoke else ROUNDS * 17,
        steps=4096 if smoke else 100000,
        samples=256 if smoke else 16384,
        audit_samples=65536,
        epsilon=BUDGET,
        grid=list(GRID),
        source={s: source_signature(s) for s in seeds},
    )


def directory(root, run, arm):
    return root / str(run["seed"]) / f"trial_{run['trial']:02}" / arm


def execute(job):
    root, run, arm, steps, samples = job
    folder = directory(root, run, arm)
    torch.set_num_threads(1)
    print("start", folder, "run_seed", run["key"], flush=True)
    train_blocks(run["seed"], arm, folder, steps, samples, run["order"], run["key"], distinct=True)
    n = len(run["order"])
    score_blocks(run["seed"], arm, folder, [*range(0, n, 17), n])
    return arm


def paired_differences(frame):
    # Resample paired expansions within each fixed warm start, never individual targets.
    rows = []
    rng = np.random.default_rng(9917)
    for metric in ["gain", "mean_risk", "peak", "over_rate"]:
        values = frame.pivot(index=["seed", "trial"], columns="arm", values=metric)
        if values.isna().any().any():
            raise ValueError("Incomplete comparison")
        for control in FIXED_ARMS[1:]:
            d = values["fixed"] - values[control]
            groups = [v.to_numpy() for _, v in d.groupby(level="seed")]
            lo = hi = np.nan
            if all(len(g) >= 2 for g in groups):
                draws = [rng.choice(g, size=(10000, len(g))).mean(1) for g in groups]
                lo, hi = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
            rows.append(
                dict(
                    metric=metric,
                    control=control,
                    pairs=len(d),
                    delta=d.groupby(level="seed").mean().mean(),
                    positive=int((d > 0).sum()),
                    negative=int((d < 0).sum()),
                    low=lo,
                    high=hi,
                )
            )
    return pd.DataFrame(rows)


def report(root, cfg, finished):
    results, steps = [], []
    for run in cfg["runs"][:finished]:
        for arm in FIXED_ARMS:
            folder = directory(root, run, arm)
            t = pd.read_csv(folder / "steps.csv")
            f = pd.read_csv(folder / "scores.csv")
            if (
                t.target.tolist() != run["order"]
                or not (t.steps == cfg["steps"]).all()
                or not np.allclose(t.target_probability, 0.5, atol=1e-12, rtol=0)
                or len(f) != 17 * (2 * len(GRID) + (cfg["blocks"] - 1) // 17)
                or f.duplicated(["block", "epsilon", "k"]).any()
                or f.isna().any().any()
            ):
                raise ValueError(f"Invalid run {folder}")
            results.append(f.assign(trial=run["trial"]))
            steps.append(t.assign(trial=run["trial"]))
    out = root / "report"
    all_steps = pd.concat(steps, ignore_index=True)
    scores = pd.concat(results, ignore_index=True)
    ids = ["seed", "trial", "arm"]
    training = all_steps.groupby(ids, as_index=False).agg(
        steps=("steps", "sum"),
        observed=("sampled_target", "mean"),
        zero_duals=("eligible_dual_sum", lambda x: (x == 0).sum()),
        improved=("delta", lambda x: (x > 1e-6).sum()),
        mean_delta=("delta", "mean"),
    )
    metrics = scores.groupby(ids + ["block", "epsilon"], as_index=False).agg(
        gain=("gain", "mean"),
        mean_risk=("risk", "mean"),
        peak=("risk", "max"),
        over_rate=("over", "mean"),
        mass=("added_mass", "mean"),
    )
    primary = metrics[(metrics.block == cfg["blocks"]) & (metrics.epsilon == BUDGET)]
    summary = metrics.groupby(["arm", "block", "epsilon"], as_index=False).agg(
        gain=("gain", "mean"),
        mean_risk=("mean_risk", "mean"),
        mean_peak=("peak", "mean"),
        worst=("peak", "max"),
        over_rate=("over_rate", "mean"),
    )
    csv(out / "steps.csv", all_steps)
    csv(out / "training.csv", training)
    csv(out / "targets.csv", scores)
    csv(out / "by_run.csv", metrics)
    csv(out / "summary.csv", summary)
    csv(out / "primary.csv", primary.merge(training, on=ids, validate="one_to_one"))
    csv(out / "paired_differences.csv", paired_differences(primary))
    json_file(
        out / "progress.json",
        dict(
            completed_pairs=finished,
            planned_pairs=len(cfg["runs"]),
            complete=finished == len(cfg["runs"]),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    root = ROOT / ("smoke_distinct" if args.smoke else "long")
    if args.status:
        cfg = config(root / "config_resolved.yaml")
        total = len(cfg["runs"]) * len(FIXED_ARMS) * cfg["blocks"]
        counts = {arm: len(list(root.glob(f"*/trial_*/{arm}/block_*.json"))) for arm in FIXED_ARMS}
        print(sum(counts.values()), "/", total, counts)
        progress = root / "report/progress.json"
        if progress.exists():
            print(store.read(progress))
        return
    with lock(root / ".lock"):
        cfg = protocol(args.smoke)
        locked_config(root, cfg)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, run in enumerate(cfg["runs"], 1):
                jobs = [(root, run, arm, cfg["steps"], cfg["samples"]) for arm in FIXED_ARMS]
                for arm in pool.map(execute, jobs):
                    print("scored", i, arm, flush=True)
                report(root, cfg, i)
                print("paired comparison", i, "/", len(cfg["runs"]), flush=True)
    print("complete", root, flush=True)


if __name__ == "__main__":
    main()
