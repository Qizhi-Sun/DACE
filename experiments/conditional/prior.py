"""One extra Actor per independent branch of frozen A and D populations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dace import checkpoints as ck
from dace.experiment import json_file, locked_config, stream
from experiments.paired import csv
from experiments.study import setup
from .expand import Guided, train
from .sampling import Samples
from .solver import refine

PARENTS = {"A": "switch", "D": "fixed_equal"}
# The fixed control keeps the original 50/25/25 split.
RULES = {
    "dual": (0.0, None),
    "half": (0.5, None),
    "equal": (1.0, None),
    "fixed": (1.0, [0.5, 0.25, 0.25]),
}


def branch(source, out, spec, seed, trial, parent, scope, rule):
    """Resume only this proposal. No proposal influences any other branch."""
    name = f"{parent}_{scope}_{rule}"
    dst = out / f"s{seed}" / f"t{trial}" / name
    file = dst / "scores.csv"
    if file.exists():
        return pd.read_csv(file)
    dst.mkdir(parents=True, exist_ok=True)
    warm, t = setup.initial(source, seed, spec)
    S = train(
        source, spec, PARENTS[parent], seed, trial, read=True, initial_state=(warm, t)
    )
    key = stream(seed, "prior-extension-v1", trial)
    k = int(np.random.default_rng(stream(key, "target")).integers(len(S.T)))
    uniform = np.full(len(S.T), 1 / len(S.T))
    single = np.eye(len(S.T))[k]
    prior = {"single": single, "mean": uniform}[scope]
    smooth, budget = RULES[rule]
    row = dst / "proposal.json"
    if not row.exists():
        trainer = Guided(t.sim, t.cfg, spec)
        policy, details = trainer.row(
            S, "switch", k, key, name, prior=prior, smooth=smooth, budget=budget
        )
        registry = {}
        ck.register(dst, registry, [policy])
        json_file(
            row, dict(name=name, role="row", key=key, k=k, registry=registry, **details)
        )
    proposal = ck.read(row)
    (segment,) = proposal["segments"]
    assert proposal["key"] == key and proposal["k"] == k
    assert segment["steps"] == spec["steps"]
    assert proposal["smooth"] == smooth and proposal["budget"] == budget
    np.testing.assert_allclose(proposal["prior"], prior)
    extended = S.clone()
    extended.apply(dst, proposal)
    assert len(extended.P) == len(S.P) + 1 and extended.Q == S.Q

    # Independent search and evaluation sample. Rebuild temporary opponents
    # for both pools rather than measuring only against pre-expansion cuts.
    batch = Samples(t.sim.game, spec["hands"], stream(seed, "conditional-eval", trial))
    choices = []
    for state in (S, extended):
        lp, (known, _, _, _), _ = refine(state, batch, spec)
        policies = [
            np.repeat(lp.solve(state.R @ uniform)[None], len(S.T), axis=0),
            lp.batch((state.R + (state.R @ uniform)[:, None]) / 2)[0],
            known,
        ]
        choices.append(policies)
    ck.save_matrices(
        dst / "frozen.npz",
        dict(loss=lp.loss, extra=lp.extra, decisions=np.stack(choices[1])),
    )
    from experiments.robust import LeducForm

    form = LeducForm(t.sim.game)
    plans = form.plans(0, extended.P)
    payoffs = form.A @ form.plans(1, S.T).T
    base = extended.p @ plans
    floor = form.values(base)[0, 0]
    records = []
    for added, policies in enumerate(choices):
        for signal, X in zip((0, 0.5, 1), policies):
            V = X @ plans[: X.shape[1]]
            outcomes = V @ payoffs
            # Average over possible signals, then over the true opponent
            # conditional on that signal: w e_k + (1-w) uniform.
            reward = (
                signal * outcomes.diagonal().mean() + (1 - signal) * outcomes.mean()
            )
            records.append(
                dict(
                    seed=seed,
                    trial=trial,
                    parent=parent,
                    scope=scope,
                    rule=rule,
                    k=k,
                    signal=signal,
                    added=added,
                    steps=segment["steps"],
                    target_mass=segment["target"],
                    mass=float(X[:, -1].mean()) if added else 0.0,
                    reward=reward,
                    full=-form.values(V - base)[0].mean(),
                    exploit=floor - form.values(V)[0].mean(),
                )
            )
    result = pd.DataFrame(records)
    csv(file, result)
    print(seed, trial, name, "ok", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("outputs_conditional/factorial_long")
    )
    parser.add_argument("--out", type=Path, default=Path("outputs_conditional/prior"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    spec = yaml.safe_load((args.source / "config_resolved.yaml").read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    locked_config(
        args.out, dict(source=str(args.source.resolve()), spec=spec, version=1)
    )
    jobs = [
        (s, j, p, scope, rule)
        for s in spec["seeds"]
        for j in range(spec["repeats"])
        for p in PARENTS
        for scope in ("single", "mean")
        for rule in RULES
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(branch, args.source, args.out, spec, *job) for job in jobs]
        data = pd.concat([task.result() for task in tasks], ignore_index=True)
    keys = ["seed", "trial", "parent", "scope", "rule", "signal", "added"]
    if (
        len(data) != 6 * len(jobs)
        or data.duplicated(keys).any()
        or data.isna().any().any()
    ):
        raise ValueError("Incomplete prior study")
    base = data[data.added == 0].groupby(["seed", "trial", "parent", "signal"])
    if base[["reward", "full", "exploit"]].std().max().max() > 1e-8:
        raise ValueError("Mismatched pre-expansion baselines")
    csv(args.out / "scores.csv", data)


if __name__ == "__main__":
    main()
