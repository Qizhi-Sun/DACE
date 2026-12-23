"""Freeze LP decisions from sampled tables. Evaluate them without feedback."""

import os

import numpy as np
import pandas as pd

from dace import banks
from dace import checkpoints as store
from dace.experiment import json_file, stream
from dace.lp import InfeasibleFrontier, nash, solve_frontier
from dace.ppo import train_br, train_relative_rival
from experiments.compare_robust import PROBS, PlanPolicy, inputs
from experiments.joint import mixtures
from experiments.paired import GRID, csv
from experiments.robust import LeducForm, restricted_rnr

from .setup import snapshots
from .train import EXT, PAIR, ROWS, milestones, prefix

EPS = 0.025
PRIMARY = [
    "C",
    "A",
    "U1",
    "U2",
    *EXT,
    "sp",
    "sp10",
    "sp-lp",
    "p0",
    "warm",
    "nash-native",
    "uniform-native",
    "psd-native",
    "anytime-native",
    "mccfr",
    "nfsp",
    "C-rnr",
    "nash-rnr",
    "ox",
    "tree-rnr",
    *["row-" + m for m in ROWS],
    *[
        f"{s}-col-{m}"
        for s in ("row-single", "nash")
        for m in ("ordinary", "single", "mean", "hybrid")
    ],
]


def sample(folder, t, key):
    cache = {}

    def table(label, P, Q):
        path = folder / (label + ".npy")
        if path.exists():
            a = np.load(path)
            if a.shape != (len(P), len(Q)):
                raise ValueError(path)
            for i, p in enumerate(P):
                for j, q in enumerate(Q):
                    cache[p, q] = a[i, j]
            return a
        a = np.zeros((len(P), len(Q)))
        for i, p in enumerate(P):
            for j, q in enumerate(Q):
                if (p, q) not in cache:
                    cache[p, q] = t.sim.draw(
                        [p], [1.0], q, stream(key, label, i, j), t.samples
                    ).mean()
                a[i, j] = cache[p, q]
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, a)
        os.replace(tmp, path)
        return a

    return table


def solve(M, R, floor):
    return np.stack([solve_frontier(M, c, floor).x for c in R.T])


def archive(folder, form, t, sets, key, seed):
    warm = sets["warm"]
    table = sample(folder, t, key)
    grid = (EPS,) if t.spec["smoke"] else GRID
    probs = (0.5,) if t.spec["smoke"] else PROBS
    base = warm.p @ form.plans(0, warm.P)
    sp = snapshots(folder / "selfplay", form.game, t.spec)
    Y = form.plans(1, warm.T)
    _, extra = banks.build_bank(form.game, t.cfg, stream(seed, "shared"), "train")
    _, new = banks.build_bank(form.game, t.cfg, stream(seed, "calibration"), "test")
    other = form.plans(1, new)
    frozen = {}

    def save(name, X, param=0, kind="known"):
        size = len(Y) if kind == "known" else len(other)
        if X.ndim == 1:
            X = np.broadcast_to(X, (size, len(X)))
        if len(X) != size or not np.isfinite(X).all():
            raise ValueError(name)
        frozen[kind, name, param] = X

    save("p0", base)
    for name in ("nfsp", "mccfr"):
        save(name, np.load(folder / f"{name}.npz")["plan"])
    save("sp", form.plans(0, [sp[-1]])[0])
    save("sp10", form.plans(0, sp[-10:]).mean(0))
    infeasible = []
    for label, opps in [("common", warm.Q), ("enlarged", warm.Q + extra)]:
        M0 = table(label + "-warm", warm.P, opps)
        for name in [*PAIR, *EXT, "sp"]:
            P = sp if name == "sp" else sets[name].P
            Z = form.plans(0, P)
            M = table(label + "-" + name, P, opps)
            R = table("targets-" + name, P, warm.T)
            for e in grid:
                try:
                    X = solve(M, R, warm.p @ M0 - e)
                except InfeasibleFrontier:
                    if name != "sp":
                        raise
                    infeasible.append(dict(method=name, bank=label, eps=e))
                    continue
                save(name + "-" + label, X @ Z, e)
                if name == "sp" and label == "common":
                    save("sp-lp", X @ Z, e)
    json_file(folder / "infeasible.json", infeasible)
    for name, S in sets.items():
        if name == "mirror":
            continue
        Z = form.plans(0, S.P)
        for e in grid:
            save(name, mixtures(S.M, S.R, S.p, e) @ Z, e)
        if name in EXT:
            native = nash(S.M)[0]
            if name == "uniform":
                native = np.ones(len(S.P)) / len(S.P)
            if name == "anytime":
                z = store.read(
                    folder
                    / "expansion"
                    / name
                    / f"weights_{t.spec['blocks'] - 1:03}.json"
                )["logits"][0]
                w = np.exp(np.r_[z, np.mean(z)] - np.max(z))
                native = w / w.sum()
            save(name + "-native", native @ Z)
        if name in ("C", "psd", "nash", "uniform", "anytime", "A", "U1", "U2", "warm"):
            new_R = table("cal-" + name, S.P, new)
            save(name, mixtures(S.M, new_R, S.p) @ Z, EPS, "cal")
        if name not in ("C", "nash"):
            continue
        save(name + "-equilibrium", nash(S.M)[0] @ Z)
        single = np.eye(len(S.P))[S.R.argmax(0)]
        save(name + "-argmax", single @ Z)
        loss = ((S.p - single) @ S.M).max(1)
        for e in grid:
            share = np.minimum(1, e / np.maximum(loss, 1e-10))[:, None]
            save(name + "-two", ((1 - share) * S.p + share * single) @ Z, e)
            save(name + "-floor", solve(S.M, S.R, (S.p @ S.M).min() - e) @ Z, e)
        for p in probs:
            save(name + "-rnr", restricted_rnr(S.M, S.R, p) @ Z, p)
        for q in ("nash", "C"):
            M = table(name + "-on-" + q, S.P, sets[q].Q)
            save(name + "-on-" + q, mixtures(M, S.R, S.p) @ Z, EPS)
    N = sets["nash"]
    x = nash(N.M)[0]
    blueprint = x @ form.plans(0, N.P)
    save("lp-blueprint", mixtures(N.M, N.R, x) @ form.plans(0, N.P), EPS)
    for name, b in [("ox", blueprint), ("ox-warm", base)]:
        save(name, form.ox(b, Y))
        save(name, form.ox(b, other), 0, "cal")
    for p in probs:
        save("tree-rnr", np.stack([form.rnr(y, p) for y in Y]), p)
    save("tree-rnr", np.stack([form.rnr(y, 0.5) for y in other]), 0.5, "cal")
    for (kind, name, p), X in list(frozen.items()):
        if name in ("sp", "sp10", "p0", "nash-native", "nfsp", "mccfr"):
            save(name, X[0], p, "cal")
    return frozen, base, blueprint, Y, other


def primary(name):
    if name.endswith("-rnr"):
        return 0.5
    if name.endswith("-native") or name in ("ox", "sp", "sp10", "p0", "nfsp", "mccfr"):
        return 0
    return EPS


def audit(folder, form, frozen, base, t, key):
    obs = inputs(form.game)
    ref = PlanPolicy(form, base, obs)
    picks = list(
        map(
            int, np.random.default_rng(key).permutation(17)[: t.spec["audit_count"] - 1]
        )
    ) + [-1]
    rivals = []
    owners = []
    for method in PRIMARY:
        tag = ("known", method, primary(method))
        if tag not in frozen:
            if method == "sp-lp":
                continue
            raise KeyError(tag)
        X = frozen[tag]
        for j, k in enumerate(picks + [-1]):
            regular = j == len(picks)
            name = f"audit-{method}-{j}"
            path = folder / "audit" / (name + ".json")
            if not path.exists():
                candidate = PlanPolicy(form, X.mean(0) if k < 0 else X[k], obs)
                args = (t.steps, stream(key, method, j), t.cfg, name)
                if regular:
                    b, stats = train_br(
                        form.game,
                        [candidate],
                        np.ones(1),
                        1,
                        *args,
                        rollout_factory=t.factory,
                    )
                else:
                    b, stats = train_relative_rival(
                        form.game,
                        [ref, candidate],
                        np.array([1.0, 0.0]),
                        np.array([0.0, 1.0]),
                        *args,
                        rollout_factory=t.factory,
                    )
                registry = {}
                store.register(path.parent, registry, [b])
                json_file(
                    path,
                    dict(
                        method=method,
                        k=k,
                        regular=regular,
                        steps=stats["actual_steps"],
                        registry=registry,
                    ),
                )
            rec = store.read(path)
            if rec["steps"] != t.steps:
                raise ArithmeticError(name)
            rivals.extend(store.load_actors(path.parent, rec, [name]))
            owners.append(method)
        print("audited", method, flush=True)
    return form.plans(1, rivals), np.array(owners)


def evaluate(
    form, frozen, base, blueprint, Y, other, independent, attacks, owners, folder
):
    A = form.A @ np.vstack([independent, attacks]).T
    cols = np.r_[np.repeat("", len(independent)), owners]
    rows = []
    for (kind, name, p), X in frozen.items():
        targets = Y if kind == "known" else other
        delta = X - base
        gain = (delta * (form.A @ targets.T).T).sum(1)
        losses = -delta @ A
        risk = losses.max(1)
        full = -form.values(delta)[0]
        worst = form.values(X)[0]
        change = form.values(base)[0][0] - worst
        if (np.maximum(risk, change) > full + 2e-7).any():
            raise ArithmeticError(name)
        ref = blueprint if name in ("lp-blueprint", "ox", "nash-native") else base
        ref_value = form.values(ref)[0][0]
        if name.startswith("ox") and min(worst) < form.values(ref)[0][0] - 1e-7:
            raise ArithmeticError(name)
        # Opponent follows the model before the board, then best responds.
        early = np.array(["[Public:" not in info for info in form.ids[1]])

        def switched(z):
            return ((form.A.T @ z.T)[early] * targets[:, early].T).sum(0) + (
                (form.H @ form.values(z)) * targets[:, form.pre].T
            ).sum(0)

        shift = switched(X) - switched(np.broadcast_to(ref, X.shape))
        own = ((X - ref) * (form.A @ targets.T).T).sum(1)
        miss = (
            (X - ref)
            * (form.A @ (0.95 * targets + 0.05 * np.roll(targets, 1, axis=0)).T).T
        ).sum(1)
        for k in range(len(X)):
            rows.append(
                dict(
                    kind=kind,
                    method=name,
                    param=p,
                    target=k,
                    gain=gain[k],
                    risk=risk[k],
                    independent=losses[k, : len(independent)].max(),
                    exclude=losses[k, cols != name].max(),
                    tail=np.sort(losses[k])[-int(np.ceil(0.1 * len(cols))) :].mean(),
                    full=full[k],
                    over=float(full[k] > EPS + 1e-8),
                    exploit=change[k],
                    vs_start=own[k],
                    exploit_vs_start=ref_value - worst[k],
                    post_board=shift[k],
                    misspecified=miss[k],
                )
            )
    csv(folder / "scores.csv", pd.DataFrame(rows))


def diagnostics(folder, form, sets, t, base, Y, key):
    from .train import COLS

    warm = sets["warm"]
    n = len(warm.P)
    pay = (form.A @ Y.T).T
    rows = []
    for mode in (*ROWS, "raw"):
        name = "row-" + mode
        if name not in sets:
            continue
        S = sets[name]
        Z = form.plans(0, S.P)
        final = mixtures(S.M, S.R, S.p)
        for i in range(len(S.P) - n):
            before = prefix(S, n + i)
            X = mixtures(before.M, before.R, before.p)
            start = X @ Z[: n + i]
            names = [name]
            if mode == "single" and i % 17 == 0:
                names += ["pilot-uniform", "pilot-shuffle"]
            for arm in names:
                tmp = before.clone()
                path = folder / "expansion" / arm
                rec = store.read(path / f"{i:03}_row.json")
                tmp.apply(path, rec)
                k = rec["k"]
                z = Z[n + i] if name == arm else form.plans(0, tmp.P[-1:])[0]
                mix = mixtures(tmp.M, tmp.R, tmp.p)
                after = mix @ np.vstack([Z[: n + i], z])
                change = ((after - start) * pay).sum(1)
                seg = rec["segments"][0]
                rows.append(
                    dict(
                        method=arm,
                        block=i + 1,
                        k=k,
                        local=change[k],
                        others=np.delete(change, k).mean(),
                        average=change.mean(),
                        gain=((after - base) * pay).sum(1).mean(),
                        initial_weight=mix[:, -1].mean(),
                        final_weight=final[:, n + i].mean() if arm == name else np.nan,
                        target_probability=seg["target_probability"],
                        target_fraction=seg["target_fraction"],
                        zero_mass=int(seg["raw_mass"] == 0),
                    )
                )
    csv(folder / "rows.csv", pd.DataFrame(rows))
    coverage = []
    for source in ("row-single", "nash"):
        S = sets[source + "-fixed"]
        Z = form.plans(0, S.P)
        # Fixed Q0 solutions, cross-target averages, and history-weighted mixtures.
        held = sample(folder, t, stream(key, "held-out-probes", source))
        X = mixtures(
            held(source + "-probe-risk", S.P, S.Q),
            held(source + "-probe-target", S.P, S.T),
            S.p,
        )
        samples = np.array(
            [
                [
                    t.sim.draw(S.P, x, b, stream(key, "history", i, j), 16).mean()
                    for i, x in enumerate(X)
                ]
                for j, b in enumerate(S.T)
            ]
        )
        w = np.exp(8 * samples)
        probe = np.vstack(
            [X, (X + np.roll(X, 1, axis=0)) * 0.5, (w / w.sum(1, keepdims=True)) @ X]
        )
        delta = probe @ Z - base
        full = -form.values(delta)[0]
        for mode in COLS:
            name = source + "-col-" + mode
            C = sets[name]
            true = -delta @ (form.A @ form.plans(1, C.Q).T)
            estimated = (C.p - probe) @ C.M
            for block, size in [(0, n), *milestones(folder, name)]:
                observed = true[:, :size].max(1)
                pred = estimated[:, :size].max(1)
                for i in range(len(probe)):
                    coverage.append(
                        dict(
                            source=source,
                            mode=mode,
                            block=block,
                            columns=size,
                            probe=i,
                            full=full[i],
                            gap=full[i] - observed[i],
                            error=observed[i] - pred[i],
                            false_safe=int(
                                pred[i] <= EPS + 1e-8 and full[i] > EPS + 1e-8
                            ),
                        )
                    )
    csv(folder / "coverage.csv", pd.DataFrame(coverage))


def run(root, seed, trial, spec, data):
    sets, t, _ = data
    folder = root / f"s{seed}" / f"t{trial}"
    key = stream(seed, "score", trial)
    form = LeducForm(t.sim.game)
    frozen, base, blueprint, Y, other = archive(folder, form, t, sets, key, seed)
    np.savez_compressed(
        folder / "frozen.npz",
        **{f"{kind}_{m}_{p}": X for (kind, m, p), X in frozen.items()},
    )
    print("frozen", len(frozen), flush=True)
    _, rivals = banks.build_bank(form.game, t.cfg, stream(seed, "independent"), "test")
    attacks, owners = audit(folder, form, frozen, base, t, stream(key, "attacks"))
    evaluate(
        form,
        frozen,
        base,
        blueprint,
        Y,
        other,
        form.plans(1, rivals),
        attacks,
        owners,
        folder,
    )
    diagnostics(folder, form, sets, t, base, Y, key)
