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
BASE = Path("outputs_online_lp_warm100_expand102/leduc/dace")
ROOT = Path("outputs_paired_dace")
SEEDS = (11, 22)
BUDGET = 0.025


def distribution(arm, mu, key):
    """Fixed = 50% risk with normalized dual direction. Uniform/shuffle retain total mass."""
    mu = np.asarray(mu, dtype=float)
    if arm not in ARMS or not len(mu) or np.any(mu < 0):
        raise ValueError("Unknown arm or invalid duals")
    total = mu.sum()
    if arm == "target":
        mu = np.zeros_like(mu)
    elif arm == "uniform":
        mu = np.full_like(mu, total / len(mu))
    elif arm == "fixed":
        mu = mu / total if total else np.full_like(mu, 1 / len(mu))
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
    game, cfg, P, Q, T, M, R, p = inputs(seed)
    sim = LeducSampler(game)
    folder = root / str(seed) / arm
    for block, k in enumerate(plan(seed)[:blocks]):
        path = folder / f"block_{block:02}.json"
        floor = relative_floor(M, p, BUDGET)
        sol = solve_frontier(M, R[:, k], floor)
        key = stream(seed, "paired-response", block)
        weights = distribution(arm, sol.mu, stream(key, "shuffle"))
        name = f"{seed}-{arm}-{block}"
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
                    row=row,
                ),
            )
        rec = store.read(path)
        asset = rec["registry"][name]
        if (
            rec["k"] != k
            or rec["seed"] != key
            or rec["stats"]["actual_steps"] != steps
            or not np.allclose(rec["weights"], weights, atol=1e-9, rtol=0)
            or file_hash(folder / asset["path"]) != asset["sha256"]
        ):
            raise ValueError(f"Inconsistent block {path}")
        row = np.array(rec["row"])
        M = np.vstack((M, row[: len(Q)]))
        R = np.vstack((R, row[len(Q) :]))
        print("ready", name, "seconds", round(rec["stats"]["elapsed_seconds"], 2), flush=True)
    return seed, arm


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
