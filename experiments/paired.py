"""Paired Leduc evaluation. Payoff samples used for scoring never enter the solver."""

from pathlib import Path

import numpy as np
import pandas as pd

from dace import checkpoints as store
from dace.experiment import write_text
from dace.lp import PayoffLP, padded_anchor
from experiments.ablation import ROOT, BUDGET, ARMS, SEEDS, inputs
from experiments.leduc import LeducSampler

SCALE = Path("outputs_risk_scale")
PRIOR = Path("outputs_sampling_coverage")
GRID = (0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050)


def csv(path, frame):
    write_text(path, frame.to_csv(index=False, lineterminator="\n"))


def frozen_scores(seed):
    attacks = sorted((SCALE / str(seed) / "independent").glob("*.json"))
    H = np.array([store.read(f)["stats"][0] for f in attacks])
    B = np.stack(
        [np.load(SCALE / "review" / "targets" / f"s{seed}_t{k}.npz")["stats"][0] for k in range(17)]
    )
    if H.shape != (44, 203) or B.shape != (17, 203):
        raise ValueError("Missing sampled payoffs")
    return B, H, attacks


def coverage(seed, M):
    cols = [M[:, :101]]
    for i in range(408):
        folder = (PRIOR if i < 34 else SCALE) / str(seed) / "coverage"
        rec = store.read(folder / f"call_{i:03}.json")
        if rec["decision"]:
            cols.append(rec["column"])
    mat = np.column_stack(cols)
    snap = store.read(SCALE / str(seed) / "coverage/stage_408.json")
    if store.fingerprint(mat.tolist()) != snap["matrix"]:
        raise ValueError("Mismatched risk matrix")
    return mat


def score_arm(job):
    seed, arm = job
    folder = ROOT / "ablation" / str(seed) / arm
    return score_blocks(seed, arm, folder, (0, 5, 10, 17))


def score_chunk(seed, folder, records, sim, P, p, T, attacks, path):
    actors = [store.load_actors(folder, r, [r["name"]])[0] for r in records]
    digest = store.fingerprint([r["registry"] for r in records])
    if not path.exists():
        rivals = list(T)
        for f in attacks:
            src = PRIOR / str(seed) if f.name.startswith("audit-") else SCALE / str(seed) / "attacks"
            rec = store.read(src / f.name)
            if rec["registry"][f.stem]["sha256"] != store.read(f)["meta"]["sha256"]:
                raise ValueError(f"Unexpected rival {f.stem}")
            rivals.extend(store.load_actors(src, rec, [f.stem]))
        values = []
        for j, b in enumerate(rivals):
            # Reuse the same random stream for old and new rows against each opponent.
            if j < len(T):
                key = int(np.load(SCALE / "review" / "targets" / f"s{seed}_t{j}.npz")["key"])
            else:
                key = store.read(attacks[j - len(T)])["meta"]["key"]
            base = sim.draw(P, p, b, key, 65536).mean()
            values.append([base - sim.draw([a], [1.0], b, key, 65536).mean() for a in actors])
        store.save_matrices(path, dict(values=values, digest=digest))
    with np.load(path) as data:
        if str(data["digest"]) != digest:
            raise ValueError("Changed policy weights")
        return data["values"]


def score_blocks(seed, arm, folder, checkpoints):
    game, _, P, Q, T, M, R, p = inputs(seed)
    sim = LeducSampler(game)
    B, H, attacks = frozen_scores(seed)
    count = checkpoints[-1]
    records = [store.read(folder / f"block_{i:02}.json") for i in range(count)]
    chunks = []
    for start in range(0, count, 17):
        name = "paired_scores.npz" if start == 0 else f"paired_scores_{start}.npz"
        chunks.append(
            score_chunk(seed, folder, records[start : start + 17], sim, P, p, T, attacks, folder / name)
        )
        print("audit", seed, arm, folder, min(start + 17, count), flush=True)
    values = np.column_stack(chunks)
    if values.shape != (61, count) or not np.isfinite(values).all():
        raise ValueError("Invalid evaluation matrix")
    B = np.column_stack((B[:, :101], values[:17]))
    H = np.column_stack((H[:, :101], values[17:]))
    steps = []
    for n, r in enumerate(records, 1):
        k = r["k"]
        c = np.asarray(r["row"])
        before = PayoffLP((p @ M - M).T, BUDGET).solve(R[:, k]) @ R[:, k]
        M = np.vstack((M, c[:101]))
        R = np.vstack((R, c[101:]))
        p = padded_anchor(p, len(M))
        after = PayoffLP((p @ M - M).T, BUDGET).solve(R[:, k]) @ R[:, k]
        steps.append(
            dict(
                seed=seed,
                arm=arm,
                block=n,
                target=k,
                delta=after - before,
                target_probability=r["weights"][0],
                dual_sum=sum(r["mu"]),
                eligible_dual_sum=sum(
                    v for j, v in enumerate(r["mu"]) if j not in r.get("excluded", [])
                ),
                steps=r["stats"]["actual_steps"],
                sampled_target=r["stats"]["opponent_counts"][0] / sum(r["stats"]["opponent_counts"]),
            )
        )
    csv(folder / "steps.csv", pd.DataFrame(steps))
    rows = []
    for n in checkpoints:
        size = 101 + n
        for eps in GRID if n in (0, count) else [BUDGET]:
            lp = PayoffLP((p @ M - M[:size]).T, eps)
            X = np.stack([lp.solve(c) for c in R[:size].T])
            gain = -np.diag(X @ B[:, :size].T)
            risk = (X @ H[:, :size].T).max(1)
            for k in range(17):
                rows.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        block=n,
                        epsilon=eps,
                        k=k,
                        gain=gain[k],
                        risk=risk[k],
                        training=(X[k] - p[:size]) @ R[:size, k],
                        added_mass=X[k, 101:].sum(),
                        over=risk[k] > BUDGET,
                    )
                )
    csv(folder / "scores.csv", pd.DataFrame(rows))
    print("scored", seed, arm, flush=True)
    return rows


def summarize_ablation(workers):
    from concurrent.futures import ProcessPoolExecutor

    root = ROOT / "ablation"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(score_arm, [(s, m) for s in SEEDS for m in ARMS])
        df = pd.DataFrame([r for arm in results for r in arm])
    csv(root / "target_scores.csv", df)
    g = df.groupby(["seed", "arm", "block", "epsilon"], as_index=False).agg(
        gain=("gain", "mean"),
        train_gain=("training", "mean"),
        risk=("risk", "max"),
        mean_risk=("risk", "mean"),
        over=("over", "sum"),
        mass=("added_mass", "mean"),
    )
    csv(root / "by_seed.csv", g)
    summary = g.groupby(["arm", "block", "epsilon"], as_index=False).agg(
        gain=("gain", "mean"),
        train_gain=("train_gain", "mean"),
        risk=("risk", "max"),
        mean_risk=("mean_risk", "mean"),
        over=("over", "sum"),
        mass=("mass", "mean"),
    )
    csv(root / "summary.csv", summary)
    print(summary[(summary.block == 17) & (summary.epsilon == BUDGET)].round(6).to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    summarize_ablation(parser.parse_args().workers)
