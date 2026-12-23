"""Freeze C, RNR and OX, then perform a shared, independent audit in Leduc."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
import pandas as pd
import torch
from open_spiel.python.algorithms import sequence_form_utils as sf

from dace import checkpoints as store
from dace.experiment import json_file, lock, stream
from dace.lp import nash
from dace.ppo import train_relative_rival
from experiments.external import SOURCE, ROOT, source_spec, panel_names, backbone
from experiments.joint import mixtures
from experiments.paired import GRID, csv
from experiments.robust import LeducForm, restricted_rnr
from experiments.three_stage import base_pool

PROBS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
PRIMARY = {"C": 0.025, "RNR_pool": 0.5, "OX": 0.0, "RNR_tree": 0.5}


class PlanPolicy:
    """A realization plan converted to conditional action probabilities for sampled play."""

    def __init__(self, form, plan, observations):
        self.rows = {}
        for info, obs in observations.items():
            row = np.zeros(form.game.n_actions)
            acts = form.acts[0][info]
            for a in acts:
                row[sf.get_action_from_key(a)] = plan[form.ids[0][a]]
            if not row.sum():
                for a in acts:
                    row[sf.get_action_from_key(a)] = 1.0
            self.rows[obs] = row / row.sum()

    def batch_probs(self, obs, masks):
        return np.array([self.rows[x.tobytes()] for x in obs])


def inputs(game):
    table = {}

    def visit(s):
        if s.is_terminal():
            return
        if s.current_player() == 0:
            table[s.information_state_string(0)] = game.inputs(s, 0)[0].tobytes()
        for a in s.legal_actions():
            visit(s.child(a))

    visit(game.game.new_initial_state())
    assert len(set(table.values())) == len(table) == 468
    return table


def c_pool(panel):
    seed = int(panel[1:].split("_")[0])
    C, _ = base_pool(SOURCE, seed, source_spec())
    folder = SOURCE / "joint" / panel / "C"
    for i in range(51):
        for role in ("row", "column"):
            rec = store.read(folder / f"{i:03}_{role}.json")
            assert (
                rec["shape"] == list(C.M.shape)
                and sum(s["steps"] for s in rec["segments"]) == 100000
            )
            C.apply(folder, rec)
    return C


def freeze(form, C, S, folder, smoke):
    # The two population methods only use their sampled tables for decisions.
    # Sequence plans of their actors are for frozen scoring and OX's blueprint.
    own = form.plans(0, S.P)
    base = S.p @ own
    old = form.plans(0, C.P)
    assert np.allclose(base, C.p @ old, atol=1e-10)
    targets = form.plans(1, S.T)
    solutions = {}
    times = {}
    start = time.perf_counter()
    for eps in (0.025,) if smoke else GRID:
        solutions["C", eps] = mixtures(C.M, C.R, C.p, eps) @ old
    times["C"] = time.perf_counter() - start
    start = time.perf_counter()
    for p in (0.5,) if smoke else PROBS:
        solutions["RNR_pool", p] = restricted_rnr(S.M, S.R, p) @ own
    times["RNR_pool"] = time.perf_counter() - start
    start = time.perf_counter()
    blueprint = nash(S.M)[0] @ own
    solutions["OX", 0.0] = form.ox(blueprint, targets)
    times["OX"] = time.perf_counter() - start
    start = time.perf_counter()
    for p in (0.5,) if smoke else PROBS:
        solutions["RNR_tree", p] = np.stack([form.rnr(t, p) for t in targets])
    times["RNR_tree"] = time.perf_counter() - start
    methods, params = zip(*solutions)
    store.save_matrices(
        folder / "frozen.npz",
        dict(
            method=methods,
            param=params,
            plans=np.stack(list(solutions.values())),
            base=base,
            blueprint=blueprint,
            targets=targets,
        ),
    )
    json_file(folder / "solve_seconds.json", times)


def audit(form, trainer, folder, panel, frozen, smoke):
    steps = 2048 if smoke else 100000
    path = folder / "audit"
    key = stream(20261223, "external-audit-v1", panel)
    obs = inputs(form.game)
    base = PlanPolicy(form, frozen["base"], obs)
    picks = np.random.default_rng(key).permutation(17)[: 1 if smoke else 5].tolist() + [
        -1
    ]
    attacks = []
    for method, param in PRIMARY.items():
        (idx,) = np.flatnonzero(
            (frozen["method"] == method) & (frozen["param"] == param)
        )
        X = frozen["plans"][idx]
        for j, k in enumerate(picks):
            name = f"audit-{method}-{j}"
            rec = path / (name + ".json")
            if not rec.exists():
                x = X.mean(0) if k == -1 else X[k]
                policy = PlanPolicy(form, x, obs)
                b, stats = train_relative_rival(
                    form.game,
                    [base, policy],
                    np.array([1.0, 0.0]),
                    np.array([0.0, 1.0]),
                    steps,
                    stream(key, method, j),
                    trainer.cfg,
                    name,
                    rollout_factory=trainer.factory,
                )
                registry = {}
                store.register(path, registry, [b])
                json_file(
                    rec,
                    dict(
                        target=k,
                        method=method,
                        steps=stats["actual_steps"],
                        registry=registry,
                    ),
                )
                print(panel, name, flush=True)
            log = store.read(rec)
            assert (
                log["steps"] == steps and log["target"] == k and log["method"] == method
            )
            attacks.extend(store.load_actors(path, log, [name]))
    return form.plans(1, attacks)


def score(form, frozen, rivals, panel):
    # Only frozen policies enter these exact evaluations. No feedback to training.
    base = frozen["base"]
    blueprint = frozen["blueprint"]
    target_pay = (form.A @ frozen["targets"].T).T
    audit_pay = form.A @ rivals.T
    v0, vb = form.values([base, blueprint])[0]
    records = []
    for method, p, X in zip(frozen["method"], frozen["param"], frozen["plans"]):
        delta = X - base
        gain = np.sum(delta * target_pay, axis=1)
        risk = (-delta @ audit_pay).max(axis=1)
        exact = -form.values(delta)[0]
        worst = form.values(X)[0]
        assert (risk <= exact + 1e-7).all() and (v0 - worst <= exact + 1e-7).all()
        if method == "OX" and worst.min() < vb - 1e-7:
            raise ArithmeticError("OX violated its own blueprint guarantee")
        for k in range(len(X)):
            records.append(
                dict(
                    panel=panel,
                    seed=int(panel[1:].split("_")[0]),
                    target=k,
                    method=method,
                    param=p,
                    primary=PRIMARY[method] == p,
                    gain=gain[k],
                    risk=risk[k],
                    over=risk[k] > 0.025,
                    full_risk=exact[k],
                    full_over=exact[k] > 0.025,
                    exploit_increase=v0 - worst[k],
                    worst=worst[k],
                    anchor_worst=v0,
                    blueprint_worst=vb,
                    vs_blueprint=vb - worst[k],
                )
            )
    return pd.DataFrame(records)


def run(job):
    panel, smoke, wait = job
    torch.set_num_threads(1)
    path = ROOT / ("smoke" if smoke else "long") / panel
    while not (path / "trained.json").exists():
        if not wait:
            raise FileNotFoundError(path)
        time.sleep(12)
    with lock(path / ".evaluation.lock"):
        S, trainer = backbone(panel, smoke, read_only=True)
        form = LeducForm(trainer.sim.game)
        if not (path / "frozen.npz").exists():
            freeze(form, c_pool(panel), S, path, smoke)
        with np.load(path / "frozen.npz") as cache:
            frozen = dict(cache)
        rivals = audit(form, trainer, path, panel, frozen, smoke)
        scores = score(form, frozen, rivals, panel)
        csv(path / "scores.csv", scores)
        print("scored", panel, flush=True)


def report(root, panels):
    from experiments.report_robust import make_report

    all_rows = pd.concat([pd.read_csv(root / p / "scores.csv") for p in panels])
    assert not all_rows.duplicated(["panel", "method", "param", "target"]).any()
    frame = all_rows.groupby(["method", "param", "primary"], as_index=False).agg(
        n=("gain", "size"),
        gain=("gain", "mean"),
        risk=("risk", "mean"),
        over=("over", "mean"),
        peak=("risk", "max"),
        full_risk=("full_risk", "mean"),
        full_over=("full_over", "mean"),
        exploit_increase=("exploit_increase", "mean"),
        vs_blueprint=("vs_blueprint", "mean"),
    )
    assert (frame.n == len(panels) * 17).all()
    csv(root / "summary.csv", frame)
    csv(
        root / "by_panel.csv",
        all_rows.groupby(["panel", "method", "param", "primary"], as_index=False).mean(
            numeric_only=True
        ),
    )
    print(frame[frame.primary].to_string(index=False), flush=True)
    make_report(root)
    json_file(root / "done.json", dict(panels=panels, rows=len(all_rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    panels = panel_names(args.smoke)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, [(p, args.smoke, args.wait) for p in panels]))
    report(ROOT / ("smoke" if args.smoke else "long"), panels)
