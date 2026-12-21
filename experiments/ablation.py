"""Paired, fixed-risk ablation of the target LP's optimal multipliers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dace import checkpoints as store
from dace.engine import Game
from dace.experiment import config, file_hash, json_file, lock, locked_config, stream
from dace.lp import relative_floor, solve_frontier
from dace.ppo import train_br
from experiments.leduc import LeducSampler

ARMS = ("dual", "target", "uniform", "fixed", "shuffle")
FIXED_ARMS = ("fixed", "fixed_uniform", "fixed_shuffle")
BASE = Path("outputs_online_lp_warm100_expand102/leduc/dace")
ROOT = Path("outputs_paired_dace")
SEEDS = (11, 22)
BUDGET = 0.025


def distribution(arm, mu, key):
    """Fixed = 50% risk with normalized dual direction. Uniform/shuffle retain total mass."""
    mu = np.asarray(mu, dtype=float)
    if (
        arm not in ARMS + FIXED_ARMS
        or mu.ndim != 1
        or not len(mu)
        or not np.isfinite(mu).all()
        or np.any(mu < 0)
    ):
        raise ValueError("Unknown arm or invalid duals")
    total = mu.sum()
    if arm == "target":
        mu = np.zeros_like(mu)
    elif arm == "uniform":
        mu = np.full_like(mu, total / len(mu))
    elif arm in FIXED_ARMS:
        if arm == "fixed_uniform" or total == 0:
            mu = np.full_like(mu, 1 / len(mu))
        else:
            mu = mu / total
            if arm == "fixed_shuffle":
                mu = np.random.default_rng(key).permutation(mu)
        return np.r_[0.5, 0.5 * mu]
    elif arm == "shuffle":
        mu = np.random.default_rng(key).permutation(mu)
    return np.r_[1.0, mu] / (1 + mu.sum())


def inputs(seed, version=100):
    src = BASE / str(seed)
    cfg = config(src / "config_resolved.yaml")
    cfg["device"] = "cpu"
    cfg["torch_threads"] = 1
    snap = store.read(src / "checkpoints" / f"{version:04}.json")
    if cfg["exact_payoffs"] or cfg["seed"] != seed or cfg["warmstart_br_rounds"] != 100:
        raise ValueError("Need sampled warm100 checkpoints")
    P, Q, T, M, R, _ = store.load_population(src, version)
    return Game(cfg["game"], cfg["game_params"]), cfg, P, Q, T, M, R, np.asarray(snap["anchor"])


def plan(seed):
    return np.random.default_rng(stream(seed, "paired-target-order")).permutation(17).tolist()


def expand(job):
    seed, arm, root, steps, samples, blocks = job
    train_blocks(seed, arm, root / str(seed) / arm, steps, samples, plan(seed)[:blocks], seed)
    return seed, arm


def training_weights(arm, mu, key, excluded=()):
    """Keep duplicated opponents in the LP, but exclude them before normalizing or shuffling."""
    keep = np.ones(len(mu) + 1, dtype=bool)
    keep[1:][list(excluded)] = False
    result = np.zeros(len(keep))
    result[keep] = distribution(arm, np.asarray(mu)[keep[1:]], key)
    return result


def train_blocks(seed, arm, folder, steps, samples, order, run_seed, *, distinct=False):
    game, cfg, P, Q, T, M, R, p = inputs(seed)
    sim = LeducSampler(game)
    for block, k in enumerate(order):
        path = folder / f"block_{block:02}.json"
        floor = relative_floor(M, p, BUDGET)
        sol = solve_frontier(M, R[:, k], floor)
        key = stream(run_seed, "paired-response", block)
        excluded = [j for j, rival in enumerate(Q) if distinct and rival.kind == T[k].kind == "uniform"]
        weights = training_weights(arm, sol.mu, stream(key, "shuffle"), excluded)
        name = f"{run_seed}-{arm}-{block}"
        if not path.exists():
            print("train", name, "target", k, flush=True)
            mask = weights > 0
            rivals = [q for q, use in zip([T[k]] + Q, mask) if use]
            a, stats = train_br(
                game,
                rivals,
                weights[mask],
                0,
                steps,
                key,
                cfg,
                name,
                rollout_factory=sim.rollout_factory(),
            )
            registry = {}
            store.register(folder, registry, [a])
            row = [
                float(sim.draw([a], [1.0], q, stream(key, "row", i), samples).mean())
                for i, q in enumerate(Q + T)
            ]
            json_file(
                path,
                dict(
                    k=k,
                    seed=key,
                    name=name,
                    registry=registry,
                    stats=stats,
                    mu=sol.mu.tolist(),
                    weights=weights.tolist(),
                    excluded=excluded,
                    row=row,
                ),
            )
        rec = store.read(path)
        asset = rec["registry"][name]
        if (
            rec["k"] != k
            or rec["seed"] != key
            or rec["stats"]["actual_steps"] != steps
            or not np.allclose(rec["mu"], sol.mu, atol=1e-9, rtol=0)
            or not np.allclose(rec["weights"], weights, atol=1e-9, rtol=0)
            or file_hash(folder / asset["path"]) != asset["sha256"]
        ):
            raise ValueError(f"Inconsistent block {path}")
        row = np.array(rec["row"])
        M = np.vstack((M, row[: len(Q)]))
        R = np.vstack((R, row[len(Q) :]))
        counts = rec["stats"]["opponent_counts"]
        print(
            "ready",
            name,
            "block",
            block + 1,
            "target_p",
            round(weights[0], 6),
            "observed",
            round(counts[0] / sum(counts), 5),
            "seconds",
            round(rec["stats"]["elapsed_seconds"], 2),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = ROOT / "ablation" if not args.smoke else ROOT / "smoke"
    seeds = [11] if args.smoke else list(SEEDS)
    steps, samples, blocks = (4096, 256, 2) if args.smoke else (100000, 16384, 17)
    with lock(root / ".lock"):
        signature = {str(s): file_hash(BASE / str(s) / "checkpoints/0100.json") for s in seeds}
        locked_config(
            root,
            dict(
                source=str(BASE),
                seeds=seeds,
                arms=list(ARMS),
                steps=steps,
                samples=samples,
                blocks=blocks,
                epsilon=BUDGET,
                source_hash=signature,
                order={s: plan(s)[:blocks] for s in seeds},
                protocol="frozen-q-v1",
            ),
        )
        jobs = [(s, m, root, steps, samples, blocks) for s in seeds for m in ARMS]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(expand, jobs):
                print("complete", result, flush=True)


if __name__ == "__main__":
    main()
