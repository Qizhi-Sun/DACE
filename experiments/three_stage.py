"""Run the row, column and factorial Leduc studies with one resumable job per matched panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from dace import banks, checkpoints as store
from dace.engine import Game
from dace.experiment import config, file_hash, json_file, lock, locked_config, stream
from dace.lp import PayoffLP
from dace.population import _Population
from experiments.ablation import BASE, BUDGET
from experiments.fixed_share import target_order, ROOT as OLD
from experiments.leduc import LeducSampler
from experiments.joint import Expansion, STAGES, Pool, mixtures
from experiments.paired import GRID, csv

ROOT = Path("outputs_three_stage")


def protocol(smoke):
    src = {}
    for seed in (11, 22):
        base = BASE / str(seed)
        files = [
            base / "config_resolved.yaml",
            base / "checkpoints/0100.json",
            base / "matrices/0100.npz",
        ]
        files.extend(
            OLD / "long" / str(seed) / "trial_00/fixed" / f"block_{i:02}.json" for i in range(51)
        )
        src[seed] = store.fingerprint([file_hash(f) for f in files])
    return dict(
        version="three-stage-v1",
        seeds=[11] if smoke else [11, 22, 33, 44],
        repeats=1 if smoke else 2,
        blocks=2 if smoke else 51,
        steps=1024 if smoke else 100000,
        samples=256 if smoke else 16384,
        check=512 if smoke else 65536,
        pilot=128 if smoke else 2048,
        audit_targets=1 if smoke else 5,
        epsilon=BUDGET,
        grid=list(GRID),
        sources=src,
        arms={k: list(v) for k, v in STAGES.items()},
        smoke=smoke,
    )


def make_warm(root, seed, cfg, sim, spec):
    folder = root / "warm" / str(seed)
    cfg = dict(
        cfg,
        output_root=str(root / "warm"),
        seed=seed,
        br_steps=spec["steps"],
        payoff_eval_episodes=spec["samples"],
        warmstart_br_rounds=2 if spec["smoke"] else 100,
        bank_ppo_steps=1024 if spec["smoke"] else cfg["bank_ppo_steps"],
    )
    with lock(folder / ".lock"):
        locked_config(folder, cfg)
        if not (folder / "checkpoints" / f"{cfg['warmstart_br_rounds']:04}.json").exists():
            _, T = banks.build_bank(sim.game, cfg, seed, "target")
            pop = _Population(sim.game, cfg, seed, folder, rollout_factory=sim.rollout_factory())
            pop.warm(T, None)
    return folder


def base_pool(root, seed, spec):
    src = BASE / str(seed if seed in (11, 22) else 11)
    cfg = dict(
        config(src / "config_resolved.yaml"),
        device="cpu",
        seed=seed,
        torch_threads=1,
        relative_reward="signed",
    )
    sim = LeducSampler(Game(cfg["game"], cfg["game_params"]))
    if seed not in (11, 22):
        src = make_warm(root, seed, cfg, sim, spec)
    snap = store.read(src / "checkpoints/0100.json")
    P, Q, T = store.groups(src, snap)
    with np.load(src / snap["matrices"]) as data:
        pool = Pool(
            P, Q, T, data["M"], data["R"], np.array(snap["anchor"]), data["M_var"] / data["M_count"]
        )
    if pool.M.shape != (101, 101) or pool.R.shape != (101, 17) or not np.isfinite(pool.variance).all():
        raise ValueError("Expected a complete, sampled warm start")
    return pool, Expansion(sim, cfg, spec)


def freeze_rows(S, trainer, root, seed):
    # Use a separate single-dual run, never an arm evaluated in the current study.
    if seed in (11, 22):
        folder = OLD / "long" / str(seed) / "trial_00/fixed"
        for i in range(51):
            rec = store.read(folder / f"block_{i:02}.json")
            row = rec["row"]
            # Historical rows have no variances. They are used only in the column study.
            S.apply(folder, dict(rec, role="row", m=row[:101], r=row[101:], variance=[np.nan] * 101))
    else:
        key = stream(seed, "fixed-share-v1", 0)
        with lock(root / "frozen" / str(seed) / ".lock"):
            for i, k in enumerate(target_order(key, 3)):
                trainer.step(
                    S,
                    root / "frozen" / str(seed),
                    i,
                    k,
                    "row",
                    "single",
                    stream(key, "paired-response", i),
                )


def corrected(S):
    # Marginal SE of (p0-e_i)^T M[:,j] for independent entry samples at fixed p0.
    # Add the exact fallback p0 as a zero-loss column in D.
    V = S.variance
    variance = (S.p**2) @ V + (1 - 2 * S.p[:, None]) * V
    D = (S.p @ S.M - S.M + 1.96 * np.sqrt(np.maximum(variance, 0))).T
    solver = PayoffLP(np.column_stack([D, np.zeros(D.shape[0])]), BUDGET)
    X = np.stack([solver.solve(np.r_[c, S.p @ c]) for c in S.R.T])
    return X[:, :-1] + X[:, [-1]] * S.p


def audit(folder, trainer, states, key, spec):
    # All arms have finished. Build one shared, fresh family of attacks per panel.
    attacks = []
    order = target_order(stream(key, "audit-targets"), 2)
    n = spec["audit_targets"]
    for h, (arm, S) in enumerate(states.items()):
        X = mixtures(S.M, S.R, S.p)
        for j, k in enumerate(order[h * n : (h + 1) * n] + [-1]):
            name = f"test-{arm}-{j}"
            path = folder / "audit" / (name + ".json")
            if not path.exists():
                mix = X.mean(0) if k < 0 else X[k]
                b, stats = trainer.response(S, mix, spec["steps"], stream(key, "fresh", arm, j), name)
                registry = {}
                store.register(path.parent, registry, [b])
                json_file(
                    path, dict(registry=registry, target=k, source=arm, steps=stats["actual_steps"])
                )
            rec = store.read(path)
            if rec["target"] != k or rec["steps"] != spec["steps"]:
                raise ValueError("Audit mismatch")
            attacks.extend(store.load_actors(path.parent, rec, [name]))
    return attacks


def evaluate(folder, stage, trainer, states, attacks, key, spec):
    result = []
    sim = trainer.sim
    for arm, S in states.items():
        path = folder / arm / "evaluation.csv"
        if path.exists():
            result.append(pd.read_csv(path))
            continue
        solutions = {(eps, False): mixtures(S.M, S.R, S.p, eps) for eps in GRID}
        if stage == "joint":
            solutions[BUDGET, True] = corrected(S)
        active = np.flatnonzero(np.vstack([S.p, *solutions.values()]).max(0) > 0)
        table = []
        for j, b in enumerate(S.T + attacks):
            ck = stream(key, "heldout", j)
            cache = folder / arm / f"test_{j:02}.npz"
            if not cache.exists():
                base = sim.draw(S.P, S.p, b, ck, spec["check"]).mean()
                row = [sim.draw([S.P[i]], [1.0], b, ck, spec["check"]).mean() - base for i in active]
                store.save_matrices(cache, dict(row=row, active=active))
            with np.load(cache) as data:
                if not np.array_equal(data["active"], active):
                    raise ValueError("Evaluation support changed")
                table.append(data["row"])
        table = np.array(table)
        records = []
        for (eps, adjust), X in solutions.items():
            pay = X[:, active] @ table.T
            for k, row in enumerate(pay):
                loss = -row[len(S.T) :]
                records.append(
                    dict(
                        arm=arm,
                        budget=eps,
                        adjusted=adjust,
                        target=k,
                        gain=row[k],
                        risk=loss.max(),
                        over=loss.max() > BUDGET,
                        excess=max(loss.max() - BUDGET, 0),
                        worst=attacks[loss.argmax()].policy_id,
                        columns=len(S.Q),
                        actors=len(S.P),
                    )
                )
        result.append(pd.DataFrame(records))
        csv(path, result[-1])
        print("evaluated", folder, arm, flush=True)
    return pd.concat(result, ignore_index=True)


def run(job):
    root, stage, seed, trial, spec = job
    torch.set_num_threads(1)
    folder = root / stage / f"s{seed}_t{trial}"
    if (folder / "complete.json").exists():
        return folder
    start = time.time()
    key = stream(seed, "joint-v1", trial)
    order = target_order(key, 3)[: spec["blocks"]]
    risk_order = target_order(stream(key, "challenge"), 3)[: spec["blocks"]]
    print("start", folder, flush=True)
    base, trainer = base_pool(root, seed, spec)
    if stage == "columns":
        freeze_rows(base, trainer, root, seed)
    states = {arm: base.clone() for arm in STAGES[stage]}
    logs = []
    for i, k in enumerate(order):
        for arm, (row, col) in STAGES[stage].items():
            S = states[arm]
            for role, mode, idx in (("row", row, k), ("column", col, risk_order[i])):
                if mode is None:
                    continue
                rec = trainer.step(S, folder / arm, i, idx, role, mode, stream(key, role, i))
                delta = rec.get("delta")
                logs.append(
                    dict(
                        arm=arm,
                        block=i + 1,
                        role=role,
                        mode=rec["mode"],
                        target=idx,
                        steps=sum(x["steps"] for x in rec["segments"]),
                        estimate_hands=spec["samples"] * (len(rec["m"]) + len(rec.get("r", [])))
                        + rec["extra_hands"],
                        mean_gain=np.mean(delta) if delta is not None else None,
                        direct_gain=delta[idx] if delta is not None else None,
                        admitted=rec.get("admit"),
                        coverage=rec.get("coverage"),
                        winner=rec.get("winner"),
                    )
                )
            print("ready", folder, arm, i + 1, S.M.shape, round(time.time() - start, 1), flush=True)
        csv(folder / "training.csv", pd.DataFrame(logs))
    attacks = audit(folder, trainer, states, stream(key, stage), spec)
    table = evaluate(folder, stage, trainer, states, attacks, stream(key, stage), spec)
    expected = len(states) * (len(GRID) + int(stage == "joint")) * 17
    if (
        len(table) != expected
        or table.isna().any().any()
        or table.duplicated(["arm", "budget", "adjusted", "target"]).any()
    ):
        raise ValueError("Bad evaluation panel")
    csv(folder / "scores.csv", table.assign(seed=seed, trial=trial))
    json_file(
        folder / "complete.json",
        dict(
            seed=seed,
            trial=trial,
            stage=stage,
            attacks=len(attacks),
            steps=sum(x["steps"] for x in logs),
            seconds=time.time() - start,
        ),
    )
    print("complete", folder, flush=True)
    return folder


def report(root, spec):
    for stage, arms in STAGES.items():
        base = root / stage
        files = sorted(base.glob("*/complete.json"))
        if not files:
            continue
        frames = [pd.read_csv(f.parent / "scores.csv") for f in files]
        data = pd.concat(frames, ignore_index=True)
        groups = ["arm", "budget", "adjusted"]
        metrics = data.groupby(["seed", "trial", *groups], as_index=False).agg(
            gain=("gain", "mean"),
            risk=("risk", "mean"),
            peak=("risk", "max"),
            over=("over", "mean"),
            excess=("excess", "mean"),
            columns=("columns", "mean"),
        )
        csv(base / "by_run.csv", metrics)
        csv(
            base / "summary.csv",
            metrics.groupby(groups, as_index=False).agg(
                runs=("seed", "size"),
                gain=("gain", "mean"),
                risk=("risk", "mean"),
                mean_peak=("peak", "mean"),
                worst=("peak", "max"),
                over=("over", "mean"),
                excess=("excess", "mean"),
            ),
        )
        primary = metrics[(metrics.budget == BUDGET) & (~metrics.adjusted)]
        rows = []
        for metric in ["gain", "risk", "peak", "over", "excess"]:
            vals = primary.pivot(index=["seed", "trial"], columns="arm", values=metric)
            if stage == "joint":
                changes = {
                    "B-A": vals.B - vals.A,
                    "C-A": vals.C - vals.A,
                    "D-A": vals.D - vals.A,
                    "D-C": vals.D - vals.C,
                    "D-B": vals.D - vals.B,
                    "interaction": vals.D - vals.C - vals.B + vals.A,
                }
                adj = metrics[(metrics.budget == BUDGET) & metrics.adjusted].pivot(
                    index=["seed", "trial"], columns="arm", values=metric
                )
                changes.update({a + "_margin": adj[a] - vals[a] for a in arms})
            else:
                changes = {a + "-" + b: vals[a] - vals[b] for a in arms for b in arms if a != b}
            for name, delta in changes.items():
                # Warm starts, not individual targets, are the independent units.
                units = delta.groupby(level=0).mean().to_numpy()
                lo = hi = None
                if len(units) >= 2:
                    rng = np.random.default_rng(6357)
                    lo, hi = np.quantile(rng.choice(units, (10000, len(units))).mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        contrast=name,
                        metric=metric,
                        pairs=len(delta),
                        warm_starts=len(units),
                        mean=units.mean(),
                        positive=int((delta > 0).sum()),
                        negative=int((delta < 0).sum()),
                        low=lo,
                        high=hi,
                    )
                )
        csv(base / "paired.csv", pd.DataFrame(rows))
        json_file(
            base / "progress.json", dict(finished=len(files), total=len(spec["seeds"]) * spec["repeats"])
        )


def prepare(job):
    root, seed, spec = job
    torch.set_num_threads(1)
    print("preparing independent warm start", seed, flush=True)
    base_pool(root, seed, spec)
    print("warm start ready", seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    root = ROOT / ("smoke" if args.smoke else "long")
    if args.status:
        for stage in STAGES:
            path = root / stage
            print(
                stage,
                "row",
                len(list(path.glob("*/*/*_row.json"))),
                "column",
                len(list(path.glob("*/*/*_column.json"))),
                "panels",
                len(list(path.glob("*/complete.json"))),
            )
        return
    with lock(root / ".lock"):
        spec = protocol(args.smoke)
        locked_config(root, spec)
        failures = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:

            def submit(seeds, trials):
                return {
                    pool.submit(run, (root, stage, seed, t, spec)): (stage, seed, t)
                    for t in trials
                    for seed in seeds
                    for stage in STAGES
                }

            first = submit([11], [0])
            warms = {
                pool.submit(prepare, (root, s, spec)): s for s in spec["seeds"] if s not in (11, 22)
            }
            if not args.smoke:
                first.update(submit([22], [0]))

            def collect(tasks):
                for future in as_completed(tasks):
                    try:
                        future.result()
                        report(root, spec)
                    except Exception as ex:
                        import traceback

                        traceback.print_exc()
                        failures.append([str(tasks[future]), str(ex)])
                        json_file(root / "failures.json", failures)

            remaining = {}
            for future in as_completed({**first, **warms}):
                if future in warms:
                    future.result()
                    remaining.update(submit([warms[future]], range(spec["repeats"])))
                else:
                    collect({future: first[future]})
            if not args.smoke:
                remaining.update(submit([11, 22], range(1, spec["repeats"])))
            collect(remaining)
        if failures:
            raise RuntimeError(f"{len(failures)} panels failed, rerun to resume")
        json_file(root / "done.json", dict(panels=len(STAGES) * len(spec["seeds"]) * spec["repeats"]))
        print("all complete", root, flush=True)


if __name__ == "__main__":
    main()
