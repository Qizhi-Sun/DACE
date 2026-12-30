"""One-row diagnostic, separate from the nine-arm long-run study."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from dace import checkpoints as ck
from dace.experiment import locked_config, stream
from experiments.paired import csv
from experiments.study import setup
from . import pricing, run
from .expand import Guided
from .sampling import Samples
from .sensitivity import audit, paired, protocol
from .solver import RiskLP, refine


ROOT = run.ROOT / "sensitivity_long"
DEST = ROOT / "diagnostics" / "matched9"
PARENTS = ("priced", "unpriced")
RULES = (*PARENTS, "diffuse", "scrambled", "flat", "local")
BLOCK = 9  # Zero based. Freeze the population after 9 paired blocks.


def branch(seed, parent):
    spec = protocol()
    base, t = setup.initial(ROOT, seed, spec)
    src = ROOT / f"s{seed}" / "t0" / "expansion" / parent
    dst = DEST / f"s{seed}" / parent
    for block in range(BLOCK):
        for role in ("row", "column"):
            base.apply(src, ck.read(src / f"{block:03}_{role}.json"))
    k = ck.read(src / f"{BLOCK:03}_row.json")["k"]
    key = stream(seed, "matched-tenth-v1")
    trainer = Guided(t.sim, t.cfg, spec)
    states = {"parent": base}
    first = None
    logs = []
    for arm in RULES:
        S = base.clone()
        row = trainer.step(S, dst / arm, BLOCK, k, "row", arm, key)
        logs.append(audit(row, spec))
        if first is None:
            first = row
        if row["segments"][0] != first["segments"][0]:
            raise ValueError("Unpaired first half")
        for field in ("prior", "mass", "pilot_gain"):
            np.testing.assert_allclose(row[field], first[field], atol=1e-8)
        states[arm] = S
    csv(dst / "allocation.csv", pd.DataFrame(logs).assign(seed=seed, parent=parent))
    # Keep the parent's risk constraints and temporary opponent identities fixed.
    # Use a fresh sample for those opponents, disjoint from both PPO phases.
    batch = Samples(t.sim.game, spec["hands"], stream(seed, "matched-score-v1"))
    model, _, plans = refine(base, batch, spec)
    own = batch.sides[0].plans(base.P)
    base_plan = base.p @ own
    target, w = pricing.contexts(len(base.T))
    choices = {}
    for arm, S in states.items():
        lp = model
        if arm != "parent":
            candidate = batch.sides[0].plans(S.P[-1:])[0]
            loss = (S.p @ S.M - S.M).T
            gap = np.stack(plans) @ (batch.estimate.T @ (base_plan - candidate))
            extra = np.column_stack([model.extra, gap])
            lp = RiskLP(loss, spec["risk"], extra, spec["beta"])
        X, _, _, obj = lp.batch(S.R @ target.T)
        choices[arm] = X, obj
        ck.save_matrices(dst / "frozen" / f"{arm}.npz", dict(x=X, objective=obj))

    from experiments.robust import LeducForm

    form = LeducForm(t.sim.game)
    plans = form.plans(0, base.P)
    p0 = base.p @ plans
    floor = form.values(p0)[0, 0]
    reward = form.A @ form.plans(1, base.T).T
    rows = []
    for arm, (X, obj) in choices.items():
        V = X[:, : len(plans)] @ plans
        if arm != "parent":
            V += X[:, [-1]] @ form.plans(0, states[arm].P[-1:])
        rows.append(
            dict(
                seed=seed,
                parent=parent,
                arm=arm,
                k=k,
                objective=w @ obj,
                reward=w @ ((V @ reward) * target).sum(1),
                full=-w @ form.values(V - p0)[0],
                exploit=floor - w @ form.values(V)[0],
                mass=w @ X[:, -1] if arm != "parent" else 0.0,
            )
        )
    scores = pd.DataFrame(rows)
    for field in ("objective", "reward", "full", "exploit"):
        scores["change_" + field] = scores[field] - scores[field].iloc[0]
    csv(dst / "scores.csv", scores)
    print("complete", seed, parent, flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    spec = protocol()
    if yaml.safe_load((ROOT / "config_resolved.yaml").read_text()) != spec:
        raise ValueError("Incompatible parent study")
    DEST.mkdir(parents=True, exist_ok=True)
    locked_config(
        DEST,
        dict(parent_spec=spec, parents=list(PARENTS), rules=list(RULES), block=BLOCK),
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(branch, s, p) for p in PARENTS for s in spec["seeds"]]
        data = pd.concat(f.result() for f in jobs)
    csv(DEST / "scores.csv", data)
    # Average the two parents within each seed. They are not independent trials.
    fields = ["change_" + f for f in ("reward", "full", "exploit", "objective")]
    means = (
        data[data.arm != "parent"]
        .groupby(["seed", "arm"], as_index=False)[fields]
        .mean()
    )
    csv(DEST / "pairs.csv", paired(means.assign(block=BLOCK + 1), ["block"], fields))


if __name__ == "__main__":
    main()
