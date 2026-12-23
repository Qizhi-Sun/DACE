"""Matched 151-round Nash-PSRO backbone for population RNR and OX-Search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from dace import checkpoints as store
from dace.experiment import config, json_file, lock, locked_config, stream
from dace.lp import nash
from dace.ppo import train_br
from experiments.three_stage import base_pool, ROOT as SOURCE

SOURCE = SOURCE / "long"
ROOT = Path("outputs_external")


def source_spec():
    spec = config(SOURCE / "config_resolved.yaml")
    if (spec["blocks"], spec["steps"], spec["smoke"]) != (51, 100000, False):
        raise ValueError("Expected the completed 51-block C experiment")
    return spec


def panel_names(smoke):
    spec = source_spec()
    names = [f"s{s}_t{t}" for t in range(spec["repeats"]) for s in spec["seeds"]]
    return names[:1] if smoke else names


def budget(panel):
    train = pd.read_csv(SOURCE / "joint" / panel / "training.csv").query("arm=='C'")
    assert len(train) == 102 and train.steps.sum() == 10_200_000
    return int(train.estimate_hands.sum())


def grow(S, trainer, folder, i, key, n, steps, method="nash"):
    path = folder / f"pair_{i:03}.json"
    if path.exists():
        rec = store.read(path)
        if rec.get("method", "nash") != method:
            raise ValueError("Different expansion method")
        if (rec["key"], rec["samples"], rec["steps"]) != (key, n, [steps] * 2):
            raise ValueError("Different checkpoint protocol")
        a, b = store.load_actors(folder, rec, rec["names"])
    else:
        start = time.perf_counter()
        x, y, _ = nash(S.M)
        if method == "uniform":
            x, y = np.full_like(x, 1 / len(x)), np.full_like(y, 1 / len(y))
        policies, used = [], []
        diversity = []
        for side, pool, mix, role in [(0, S.Q, y, "row"), (1, S.P, x, "column")]:
            if method == "anytime":
                break
            active = np.flatnonzero(mix)
            actor, stats = train_br(
                trainer.sim.game,
                [pool[j] for j in active],
                mix[active],
                side,
                steps,
                stream(key, role, i),
                trainer.cfg,
                f"psro-{role}-{i}",
                own_population=(S.P if side == 0 else S.Q) if method == "psd" else None,
                rollout_factory=trainer.factory,
            )
            policies.append(actor)
            used.append(stats["actual_steps"])
            diversity.append(stats["psd_mean_kl"])
        if method == "anytime":
            policies, used = anytime_pair(S, trainer, folder, i, key, steps)
        assert used == [steps] * 2
        a, b = policies
        row = trainer.row_table(S, a, stream(key, "matrix", i), n)
        col = [
            trainer.sim.draw([p], [1.0], b, stream(key, "col", i, j), n).mean()
            for j, p in enumerate(S.P + [a])
        ]
        registry = {}
        store.register(folder, registry, policies)
        rec = dict(
            key=key,
            method=method,
            psd_kl=diversity,
            names=[a.policy_id, b.policy_id],
            registry=registry,
            samples=n,
            steps=used,
            hands=(len(row) + len(col)) * n,
            row=row.tolist(),
            col=col,
            seconds=time.perf_counter() - start,
        )
        json_file(path, rec)
        print(folder.name, i + 1, round(rec["seconds"], 2), flush=True)
    S.M = np.column_stack([np.vstack([S.M, rec["row"][:-17]]), rec["col"]])
    S.R = np.vstack([S.R, rec["row"][-17:]])
    S.P.append(a)
    S.Q.append(b)
    S.p = np.r_[S.p, 0.0]
    S.variance = np.pad(S.variance, ((0, 1), (0, 1)), constant_values=np.nan)
    return rec


def anytime_pair(S, t, folder, i, key, steps):
    """APSRO variant. Update both restricted mixtures against partial responses."""
    logs = [np.zeros(len(S.P)), np.zeros(len(S.Q))]
    if i:
        previous = store.read(folder / f"weights_{i - 1:03}.json")
        logs = [np.r_[v, np.mean(v)] for v in previous["logits"]]
    states = [{}, {}]
    used = [0, 0]
    for part in range(4):
        pair = []
        for side, pool in enumerate((S.Q, S.P)):
            z = logs[1 - side]
            w = np.exp(z - z.max())
            a, stats = train_br(
                t.sim.game,
                pool,
                w / w.sum(),
                side,
                steps // 4,
                stream(key, "anytime", i, part, side),
                t.cfg,
                f"any-{side}-{i}",
                rollout_factory=t.factory,
                continuation=states[side],
            )
            used[side] += stats["actual_steps"]
            pair.append(a)

        def payoff(a, b, j, side):
            return t.sim.draw(
                [a], [1.0], b, stream(key, "hedge", i, part, j, side), t.spec["pilot"]
            ).mean()

        rate = np.sqrt(2 * np.log(len(S.P)) / (1 + i * 4 + part))
        logs[0] += rate * np.array(
            [payoff(a, pair[1], j, 0) for j, a in enumerate(S.P)]
        )
        logs[1] -= rate * np.array(
            [payoff(pair[0], b, j, 1) for j, b in enumerate(S.Q)]
        )
    json_file(folder / f"weights_{i:03}.json", dict(logits=[z.tolist() for z in logs]))
    return pair, used


def backbone(panel, smoke=False, read_only=False):
    torch.set_num_threads(1)
    seed, trial = map(int, panel[1:].split("_t"))
    spec = source_spec()
    S, trainer = base_pool(SOURCE, seed, spec)
    path = ROOT / ("smoke" if smoke else "long") / panel
    if read_only and not (path / "trained.json").exists():
        raise FileNotFoundError(path)
    key = stream(seed, "joint-v1", trial)
    blocks, steps = (1, 2048) if smoke else (51, 100000)
    limit = budget(panel)
    # Both response networks see the same pre-update Nash mixture pair.
    cells = (101 + blocks) ** 2 - 101**2 + 17 * blocks
    n = 256 if smoke else limit // cells
    with lock(path / ".lock"):
        locked_config(
            path,
            dict(
                version=1,
                source=spec["sources"],
                panel=panel,
                steps=steps,
                blocks=blocks,
                cap=limit,
                per_cell=n,
            ),
        )
        logs = [grow(S, trainer, path, i, key, n, steps) for i in range(blocks)]
        hands = sum(x["hands"] for x in logs)
        total = 20_000_000 + sum(sum(x["steps"]) for x in logs)
        assert hands == n * cells <= limit
        assert smoke or total == 30_200_000
        if not read_only:
            json_file(
                path / "trained.json",
                dict(
                    ppo_steps=total,
                    expansion_hands=hands,
                    unused=limit - hands,
                    expansion_seconds=sum(x["seconds"] for x in logs),
                ),
            )
    return S, trainer


def train(job):
    backbone(*job)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    jobs = [(name, args.smoke) for name in panel_names(args.smoke)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(train, jobs))
