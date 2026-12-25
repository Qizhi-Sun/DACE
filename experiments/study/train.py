"""Paired E1--E3 training. No full-game solver or test-bank dependency."""

import os

from dace import checkpoints as store
from dace.experiment import json_file, stream
from experiments.external import grow
from experiments.fixed_share import target_order

from .setup import DEV, initial

PAIR = {
    "C": ("single", "hybrid"),
    "A": ("single", "single"),
    "U1": ("uniform", "single"),
    "U2": ("uniform", "hybrid"),
}
EXT = ("nash", "uniform", "psd", "anytime")
ROWS = ("single", "shuffle", "uniform", "loss", "target_only")
COLS = ("single", "ordinary", "mean", "hybrid")


def train(root, seed, trial, spec, read=False, online_only=False):
    if online_only and not read:
        raise ValueError("Online replay must use frozen checkpoints")
    path = root / f"s{seed}" / f"t{trial}" / "expansion"
    key = stream(seed, "study", trial)
    warm, t = initial(root, seed, spec)
    mirror, mt = initial(root, seed, spec, 1)
    if not read and os.getenv("DACE_ACCELERATOR"):
        t.cfg["psd_device"] = os.environ["DACE_ACCELERATOR"]
        print("PSD device", t.cfg["psd_device"], flush=True)
    arms = ROWS + (("raw",) if seed in DEV or spec["smoke"] else ())
    sets = {"warm": warm, "mirror": mirror}
    sets.update({a: warm.clone() for a in [*PAIR, *EXT, *["row-" + m for m in arms]]})
    order = target_order(key, 3)[: spec["blocks"]]
    assert len(order) == spec["blocks"]
    ledger = {}

    def step(name, S, role, mode, i, k, trainer=t):
        folder = path / name
        f = folder / f"{i:03}_{role}.json"
        if read and not f.exists():
            raise FileNotFoundError(f)
        rec = trainer.step(S, folder, i, k, role, mode, stream(key, role, i))
        ledger[name] = ledger.get(name, 0) + sum(v["steps"] for v in rec["segments"])

    for i, k in enumerate(order):
        for name, (row, col) in PAIR.items():
            if online_only and name != "C":
                continue
            step(name, sets[name], "row", row, i, k)
            step(name, sets[name], "column", col, i, k)
        step("mirror", mirror, "row", "single", i, k, mt)
        step("mirror", mirror, "column", "hybrid", i, k, mt)
        for name in EXT:
            if online_only and name not in ("nash", "psd"):
                continue
            if read and not (path / name / f"pair_{i:03}.json").exists():
                raise FileNotFoundError(name)
            rec = grow(sets[name], t, path / name, i, key, t.samples, t.steps, name)
            ledger[name] = ledger.get(name, 0) + sum(rec["steps"])
        if online_only:
            continue
        if i % 17 == 0:
            for mode in ("shuffle", "uniform"):
                step("pilot-" + mode, sets["row-single"].clone(), "row", mode, i, k)
        for mode in arms:
            step("row-" + mode, sets["row-" + mode], "row", mode, i, k)
        if not read:
            print("E1/E3", seed, trial, i + 1, k, flush=True)
    if online_only:
        return {k: sets[k] for k in ("C", "mirror", "nash", "psd")}, t, mt
    for source in ("row-single", "nash"):
        start = sets[source].clone()
        n = len(warm.Q)
        start.Q = warm.Q.copy()
        start.M = start.M[:, :n]
        start.variance = start.variance[:, :n]
        sets[source + "-fixed"] = start
        for mode in COLS:
            name = source + "-col-" + mode
            S = sets[name] = start.clone()
            for i, k in enumerate(order):
                step(name, S, "column", mode, i, k)
                if not read:
                    print("E2", seed, trial, name, i + 1, len(S.Q), flush=True)
    for name, count in ledger.items():
        units = (
            len(order[::17])
            if name.startswith("pilot-")
            else len(order) * (2 if name in (*PAIR, *EXT, "mirror") else 1)
        )
        if count != units * t.steps:
            raise ArithmeticError(name)
    if not read:
        json_file(
            path / "summary.json",
            dict(
                order=order,
                additional_steps=ledger,
                warm_steps=spec["warm"] * 2 * t.steps,
            ),
        )
    return sets, t, mt


def load_sets(root, seed, trial, spec, *, online_only=False):
    return train(root, seed, trial, spec, read=True, online_only=online_only)


def prefix(S, n):
    from experiments.joint import Pool

    return Pool(S.P[:n], S.Q, S.T, S.M[:n], S.R[:n], S.p[:n], S.variance[:n])


def milestones(folder, method):
    for path in sorted((folder / "expansion" / method).glob("*_column.json")):
        rec = store.read(path)
        yield rec["block"] + 1, rec["shape"][1] + int(rec["admit"])
