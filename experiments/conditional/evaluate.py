"""Freeze sampled decisions first. Only the scoring pass sees exact returns."""

from pathlib import Path

import numpy as np
import pandas as pd
from dace import banks, checkpoints as ck
from dace.experiment import stream, json_file
from dace.lp import nash, InfeasibleFrontier
from dace.ppo import train_br, train_relative_rival
from experiments.paired import csv, GRID
from experiments.robust import LeducForm, restricted_rnr
from experiments.study import setup, offline
from experiments.study.online import match, models_for
from .expand import train
from .run import ARMS
from .sampling import Samples
from .solver import refine, RiskLP

ONLINE = ("C", "U2", "dual", "adaptive", "switch", "nash", "psd")
RNR = (0.1, 0.2, 0.35, 0.5)
RATES = (0.25, 0.5, 0.75, 1.0)


def freeze(root, spec, seed, trial, warm, t, folder):
    key = stream(seed, "conditional-eval", trial)
    batch = Samples(t.sim.game, spec["hands"], key)
    table = offline.sample(folder, t, key)
    frozen = {}
    missing = []
    for arm in spec.get("controls", (*ARMS, "sp-lp")):
        ref = None
        if arm == "sp-lp":
            S = warm.clone()
            S.P = setup.snapshots(folder / "selfplay", t.sim.game, spec)
            S.M = table("sp-m", S.P, S.Q)
            S.R = table("sp-r", S.P, S.T)
            ref = (
                warm.p @ table("sp-warm", warm.P, S.Q),
                warm.p @ batch.sides[0].plans(warm.P),
            )
            pm = ref[0]
        else:
            S = train(root, spec, arm, seed, trial, read=True, initial_state=(warm, t))
            pm = S.p @ S.M
        for eps in GRID:
            try:
                frozen[arm, "basic", eps] = offline.solve(S.M, S.R, pm - eps)
            except InfeasibleFrontier:
                if ref is None:
                    raise
                missing.append([arm, "basic", eps])
        if (arm, "basic", spec["risk"]) not in frozen:
            continue
        for mode in ("board", "whole", "private", "both"):
            paired = mode == "whole" and arm in spec.get("paired_whole", [])
            if mode != "board" and arm not in ("C", "dual") and not paired:
                continue
            for beta in RATES if mode == "board" else (spec["beta"],):
                model, result, _ = refine(
                    S, batch, dict(spec, beta=beta), mode=mode, reference=ref
                )
                frozen[arm, mode, beta] = result[0]
                if mode == "board" and beta == spec["beta"]:
                    ck.save_matrices(
                        folder / "solver" / (arm + ".npz"),
                        dict(loss=model.loss, extra=model.extra),
                    )
        if ref is None:
            frozen[arm, "cap", spec["auxiliary"]] = refine(
                S, batch, spec, cap=spec["auxiliary"]
            )[1][0]
            if arm in ("C", "dual", "switch", "nash"):
                for prob in RNR:
                    frozen[arm, "rnr", prob] = restricted_rnr(S.M, S.R, prob)
        print("frozen", arm, flush=True)
    ck.save_matrices(
        folder / "mixtures.npz", {"|".join(map(str, k)): x for k, x in frozen.items()}
    )
    json_file(folder / "infeasible.json", missing)
    return frozen


def probes(folder, S, t, mixes, seed, trial):
    """Matched attackers trained against frozen mixtures. Never pass them to refine."""
    path = folder / "probes"
    rng = np.random.default_rng(stream(seed, "probe-target", trial))
    records = []
    for k in [0, int(rng.integers(8)) * 2 + 1, int(rng.integers(8)) * 2 + 2]:
        x = mixes[k]
        active = np.flatnonzero(S.p + x)
        actors = [S.P[j] for j in active]
        key = stream(seed, "fixed-probe", trial, k)
        for reward in ("ordinary", "signed", "conditional"):
            name = f"{reward}-{k}"
            file = path / (name + ".json")
            if not file.exists():
                cfg = dict(t.cfg, relative_reward=reward)
                if reward == "ordinary":
                    b, stats = train_br(
                        t.sim.game, actors, x[active], 1, t.steps, key, cfg, name
                    )
                else:
                    b, stats = train_relative_rival(
                        t.sim.game,
                        actors,
                        S.p[active],
                        x[active],
                        t.steps,
                        key,
                        cfg,
                        name,
                    )
                if stats["actual_steps"] != t.steps:
                    raise ArithmeticError(name)
                test = stream(key, "validate")
                loss = t.sim.draw(S.P, S.p, b, test, t.spec["check"]) - t.sim.draw(
                    S.P, x, b, test, t.spec["check"]
                )
                registry = {}
                ck.register(path, registry, [b])
                json_file(
                    file,
                    dict(
                        registry=registry,
                        seed=seed,
                        trial=trial,
                        target=k,
                        reward=reward,
                        steps=t.steps,
                        loss=float(loss.mean()),
                        se=float(loss.std(ddof=1) / np.sqrt(len(loss))),
                    ),
                )
            records.append({k: v for k, v in ck.read(file).items() if k != "registry"})
    csv(folder / "probes.csv", pd.DataFrame(records))


def evaluate(root, spec, seed, trial):
    folder = root / f"s{seed}" / f"t{trial}"
    warm, t = setup.initial(Path(spec.get("source", root)), seed, spec)
    frozen = freeze(root, spec, seed, trial, warm, t, folder)
    if "controls" not in spec:
        C = train(root, spec, "C", seed, trial, read=True, initial_state=(warm, t))
        probes(folder, C, t, frozen["C", "basic", spec["risk"]], seed, trial)
    form = LeducForm(t.sim.game)
    base = warm.p @ form.plans(0, warm.P)
    targets = form.plans(1, warm.T)
    _, new = banks.build_bank(t.sim.game, t.cfg, stream(seed, "audit"), "test")
    audit = form.A @ form.plans(1, new).T
    R = form.A @ targets.T
    worst = form.values(base)[0, 0]
    early = np.array(["[Public:" not in info for info in form.ids[1]])

    def post_board(V):
        first = (form.A.T @ V.T)[early] * targets[:, early].T
        late = (form.H @ form.values(V)) * targets[:, form.pre].T
        return first.sum(0) + late.sum(0)

    base_shift = post_board(np.tile(base, (len(targets), 1)))
    rows = []

    def score(arm, mode, param, V):
        delta = V - base
        gain = (delta @ R).diagonal()
        full = -form.values(delta)[0]
        attack = (-delta @ audit).max(1)
        change = worst - form.values(V)[0]
        shift = post_board(V) - base_shift
        if (np.maximum(attack, change) > full + 1e-6).any():
            raise ArithmeticError("Inconsistent audit")
        for k in range(len(targets)):
            rows.append(
                dict(
                    seed=seed,
                    trial=trial,
                    method=arm,
                    solver=mode,
                    param=param,
                    target=k,
                    gain=gain[k],
                    full=full[k],
                    audit=attack[k],
                    exploit=change[k],
                    post_board=shift[k],
                )
            )

    for arm in spec.get("controls", (*ARMS, "sp-lp")):
        if arm == "sp-lp":
            own = form.plans(0, setup.snapshots(folder / "selfplay", t.sim.game, spec))
            score("sp", "native", 0, np.tile(own[-1], (len(targets), 1)))
        else:
            S = train(root, spec, arm, seed, trial, read=True, initial_state=(warm, t))
            own = form.plans(0, S.P)
            if arm == "nash":
                blueprint = nash(S.M)[0] @ own
                score("nash", "native", 0, np.tile(blueprint, (len(targets), 1)))
                score("ox", "tree", 0, form.ox(blueprint, targets))
        for (method, mode, param), X in frozen.items():
            if method == arm:
                score(method, mode, param, X @ own)
    for p in () if "controls" in spec else RNR:
        score("tree-rnr", "tree", p, np.stack([form.rnr(y, p) for y in targets]))
    csv(folder / "scores.csv", pd.DataFrame(rows))


def online(root, spec, seed, trial):
    folder = root / f"s{seed}" / f"t{trial}"
    warm, t = setup.initial(Path(spec.get("source", root)), seed, spec)
    key = stream(seed, "conditional-online", trial)
    templates, rivals = banks.build_bank(t.sim.game, t.cfg, seed, "test")
    count = spec["eval_matches"]
    games = [g for g in templates for _ in range(count)]
    horizon = 4 if spec["smoke"] else 64
    for arm in spec.get("online_controls", spec.get("controls", ONLINE)):
        dst = folder / "online" / arm
        dst.mkdir(exist_ok=True, parents=True)
        if (dst / "results.csv").exists():
            continue
        if arm == "sp":
            S = warm.clone()
            S.P = setup.snapshots(folder / "selfplay", t.sim.game, spec)
            S.M = np.load(folder / "sp-m.npy")
            # The native final snapshot does not use a risk solver or a history model.
            S.p = np.eye(1, len(S.P), len(S.P) - 1)[0]
            models, solver, modes = [], None, ("sp",)
        else:
            S = train(root, spec, arm, seed, trial, read=True, initial_state=(warm, t))
            models = models_for(dst, S, t, key, seed)
            with np.load(folder / "solver" / (arm + ".npz")) as z:
                solver = RiskLP(z["loss"], spec["risk"], z["extra"], spec["beta"])
            modes = spec.get("online_modes", ("lp", "static"))
        rows = []
        for mode in modes:
            r, _, pressure = match(
                S,
                t,
                models,
                mode,
                rivals,
                key,
                len(games),
                horizon,
                templates=games,
                solver=solver,
            )
            for j, g in enumerate(templates):
                ix = slice(j * count, (j + 1) * count)
                for h in spec.get("horizons", [4, 16, 32, 64]):
                    if h > horizon:
                        continue
                    rows.append(
                        dict(
                            seed=seed,
                            trial=trial,
                            method=arm,
                            mode=mode,
                            h=h,
                            family=g.family,
                            opponent=g.identity,
                            reward=r[:h, ix].mean(),
                            pressure=pressure[:h, ix].mean() if arm != "sp" else None,
                        )
                    )
        csv(dst / "results.csv", pd.DataFrame(rows))


def report(root, spec, seed, trial):
    dirs = [
        root / f"s{s}" / f"t{j}" for s in spec["seeds"] for j in range(spec["repeats"])
    ]
    results = pd.concat(
        [pd.read_csv(d / "scores.csv") for d in dirs], ignore_index=True
    )
    online = pd.concat(
        [pd.read_csv(d / "online" / a / "results.csv") for d in dirs for a in ONLINE]
    )
    folder = root / "report"
    folder.mkdir(exist_ok=True)
    csv(folder / "scores.csv", results)
    csv(folder / "probes.csv", pd.concat([pd.read_csv(d / "probes.csv") for d in dirs]))
    csv(folder / "online.csv", online)
    cols = ["method", "solver", "param"]
    byseed = results.groupby(cols + ["seed"])[
        ["gain", "full", "audit", "exploit", "post_board"]
    ].mean()
    csv(folder / "seeds.csv", byseed.reset_index())
    summary = (
        byseed.groupby(cols)
        .mean()
        .join(results.groupby(cols).full.quantile(0.95).rename("p95"))
    )
    summary["observations"] = results.groupby(cols).size()
    summary["worst"] = results.groupby(cols).full.max()
    summary["over"] = (
        results.assign(over=results.full > spec["risk"] + 1e-8)
        .groupby(cols)
        .over.mean()
    )
    csv(folder / "summary.csv", summary.reset_index())
    paired = []
    for (s, t), panel in results.groupby(["seed", "trial"]):
        for solver, param in [("board", spec["beta"]), ("basic", spec["risk"])]:
            ref = panel[
                (panel.solver == solver)
                & (panel.param == param)
                & panel.method.isin(["nash", "psd", "anytime", "uniform", "sp-lp"])
            ]
            means = ref.groupby("method")[["gain", "full"]].mean()
            for a in ("C", "U2", "dual", "equal", "shuffle", "adaptive", "switch"):
                ours = panel[
                    (panel.solver == "board")
                    & (panel.param == spec["beta"])
                    & (panel.method == a)
                ]
                if len(ours) != 17:
                    raise ValueError(a)
                paired.append(
                    dict(
                        seed=s,
                        trial=t,
                        arm=a,
                        baseline=solver,
                        n_controls=len(means),
                        gain=ours.gain.mean(),
                        full=ours.full.mean(),
                        best_gain=means.gain.max(),
                        min_full=means.full.min(),
                    )
                )
    csv(folder / "paired.csv", pd.DataFrame(paired))
    # The strongest reference can differ across trials. Average each method's
    # two trials before taking the extrema for the seed-level primary endpoint.
    panel = byseed.reset_index()
    counts = results.groupby(cols + ["seed"]).size()
    complete = counts[counts == 17 * spec["repeats"]].index
    panel = panel.set_index(cols + ["seed"]).loc[complete].reset_index()
    primary = panel[(panel.solver == "board") & (panel.param == spec["beta"])]
    comparisons = []
    for solver, param in [("board", spec["beta"]), ("basic", spec["risk"])]:
        ref = panel[
            (panel.solver == solver)
            & (panel.param == param)
            & panel.method.isin(["nash", "psd", "anytime", "uniform", "sp-lp"])
        ]
        limits = ref.groupby("seed").agg(
            best_gain=("gain", "max"),
            min_full=("full", "min"),
            n_controls=("method", "size"),
        )
        current = primary[
            primary.method.isin(
                ["C", "U2", "dual", "equal", "shuffle", "adaptive", "switch"]
            )
        ].join(limits, on="seed")
        current["baseline"] = solver
        current["gain_margin"] = current.gain - current.best_gain
        current["risk_margin"] = current.min_full - current.full
        current["wins_all"] = (
            (current.n_controls == 5)
            & (current.gain_margin > 0)
            & (current.risk_margin > 0)
        )
        comparisons.append(current)
    csv(folder / "primary.csv", pd.concat(comparisons))
    csv(
        folder / "online_summary.csv",
        online.groupby(["method", "mode", "h"])[["reward", "pressure"]]
        .mean()
        .reset_index(),
    )
