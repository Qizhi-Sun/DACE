"""Shared step accounting, frozen populations and block-level recovery."""

import os
import pickle
import numpy as np
from dace.experiment import json_file, stream
from dace.lp import nash, PayoffLP
from experiments.conditional.expand import switch_weights
from experiments.joint import Pool


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as f:
        pickle.dump(data, f, protocol=5)
    os.replace(tmp, path)


def read(path):
    with path.open("rb") as f:
        return pickle.load(f)


def bank(game, seed, split):
    """Disjoint rule and PPO opponents. No trained population sees the test split."""
    key = stream(seed, game.name, game.seat, "bank", split)
    out = [game.rule(1)] if split == "target" else []
    for i in range(game.spec["pairs"]):
        out.append(
            game.style(1, i, split, stream(key, i))
            if hasattr(game, "style")
            else game.rule(1, stream(key, i))
        )
        spar = [game.rule(0, stream(key, i, j)) for j in range(3)]
        pi, _ = game.train(
            1, spar, [1] * 3, stream(key, "learn", i), game.spec["bank_steps"]
        )
        out.append(pi)
    return out


def append_pair(game, S, a, b, key):
    n = game.spec["samples"]
    row = game.matrix([a], S.Q + S.T, n, stream(key, "row"))
    col = game.matrix(S.P + [a], [b], n, stream(key, "column"))
    S.M = np.column_stack([np.vstack([S.M, row[:, : len(S.Q)]]), col])
    S.R = np.vstack([S.R, row[:, len(S.Q) :]])
    S.P.append(a)
    S.Q.append(b)
    S.p = np.r_[S.p, 0.0]


def guided(game, S, arm, k, key):
    cfg = game.spec
    model, (_, mu, nu, _), extra = game.solve(S, k, stream(key, "search"))
    fixed = arm == "fixed_equal"
    w = switch_weights(
        mu[k],
        nu[k],
        "equal" if fixed else "dual",
        key,
        [0.5, 0.25, 0.25] if fixed else None,
    )
    rivals = [S.T[k], *S.Q, *extra]
    head, stats = game.train(0, rivals, w, stream(key, "p"), cfg["steps"])
    a = head if arm == "dual" else game.stitch(S, head, rivals, w, stream(key, "tail"))
    n = cfg["samples"]
    row = game.matrix([a], S.Q + S.T, n, stream(key, "row"))
    S.P.append(a)
    S.p = np.r_[S.p, 0.0]
    S.M = np.vstack([S.M, row[:, : len(S.Q)]])
    S.R = np.vstack([S.R, row[:, len(S.Q) :]])
    # Attack the post-expansion solutions without exposing the sampled branch.
    lp = PayoffLP((S.p @ S.M - S.M).T, cfg["risk"])
    X = np.stack([lp.solve(c) for c in S.R.T])
    b, other = game.train(
        1, S.P, X.mean(0), stream(key, "q"), cfg["steps"], relative=S.p
    )
    col = game.matrix(S.P, [b], n, stream(key, "column")).ravel()
    loss = (S.p - X) @ col
    j = int(loss.argmax())
    confirmed = None
    if loss[j] > cfg["risk"]:
        confirmed = float(
            (S.p - X[j])
            @ game.matrix(S.P, [b], cfg["confirm"], stream(key, "confirm"))[:, 0]
        )
        if confirmed > cfg["risk"]:
            S.Q.append(b)
            S.M = np.column_stack([S.M, col])
    return dict(
        target=k,
        mu=mu[k].tolist(),
        nu=nu[k].tolist(),
        w=w.tolist(),
        counts=stats["opponent_counts"],
        confirmed=confirmed,
        worst=float(loss[j]),
        steps=stats["actual_steps"] + other["actual_steps"],
    )


def train(game, folder, arm, seed):
    cfg = game.spec
    path = folder / arm / "state.pkl"
    root = stream(seed, game.name, game.seat)
    steps = cfg["steps"]
    warm = cfg["warm"]
    count = warm if arm == "warm" else cfg["blocks"] + (warm if arm == "sp" else 0)
    if path.exists():
        S, i, states = read(path)
    elif arm in ("warm", "sp"):
        P, Q = [game.rule(0)], [game.rule(1)]
        T = bank(game, seed, "target") if arm == "warm" else []
        R = (
            game.matrix(P, T, cfg["samples"], stream(root, "R"))
            if T
            else np.empty((1, 0))
        )
        S = Pool(
            P,
            Q,
            T,
            game.matrix(P, Q, cfg["samples"], stream(root, "M")),
            R,
            np.ones(1),
            None,
        )
        i, states = 0, [{}, {}]
    else:
        S, i0, _ = read(folder / "warm" / "state.pkl")
        assert i0 == warm
        i, states = 0, [{}, {}]
    rng = np.random.default_rng(stream(root, "permutation"))
    order = np.concatenate([rng.permutation(2 * cfg["pairs"] + 1) for _ in range(3)])
    for j in range(i, count):
        key = stream(
            root, "warm" if arm == "warm" else "sp" if arm == "sp" else "expand", j
        )
        if arm in ("switch", "dual", "fixed_equal"):
            rec = guided(game, S, arm, int(order[j]), key)
        else:
            sp = arm == "sp"
            x, y, _ = nash(S.M) if not sp else ([1.0], [1.0], 0.0)
            aid, bstats = game.train(
                0,
                S.Q[-1:] if sp else S.Q,
                y,
                stream(key, "p"),
                steps,
                reference=S.P if arm == "psd" else None,
                state=states[0] if sp else None,
            )
            bid, cstats = game.train(
                1,
                S.P[-1:] if sp else S.P,
                x,
                stream(key, "q"),
                steps,
                reference=S.Q if arm == "psd" else None,
                state=states[1] if sp else None,
            )
            if sp:
                S.P.append(aid)
                S.Q.append(bid)
            else:
                append_pair(game, S, aid, bid, key)
                if arm == "warm":
                    S.p = nash(S.M)[0]
            rec = dict(
                steps=bstats["actual_steps"] + cstats["actual_steps"],
                diversity=[bstats["psd_mean_kl"], cstats["psd_mean_kl"]],
            )
        assert rec["steps"] == steps * 2
        total = 2 * steps * (j + 1 + (0 if arm in ("sp", "warm") else warm))
        rec.update(block=j + 1, total=total, P=len(S.P), Q=len(S.Q), seed=seed, key=key)
        json_file(path.parent / f"{j:03}.json", rec)
        save(path, (S, j + 1, states))
        print(game.name, seed, game.seat, arm, j + 1, count, total, flush=True)
    assert len(S.P) == 1 + (warm if arm == "warm" else warm + cfg["blocks"])
    if arm == "warm":
        for split in ("history", "test"):
            out = folder / (split + ".pkl")
            if not out.exists():
                save(out, bank(game, seed, split))


def frozen(game, folder, arm, seed):
    S, j, _ = read(folder / arm / "state.pkl")
    if arm != "sp":
        return S
    # One extra reference action for the common safety fallback. No warm actor
    # is exposed individually in the self-play population.
    base, _, _ = read(folder / "warm" / "state.pkl")
    P = [game.anchor(base), *S.P[1:]]
    n = game.spec["samples"]
    key = stream(seed, "snapshots")
    return Pool(
        P,
        base.Q,
        base.T,
        game.matrix(P, base.Q, n, key),
        game.matrix(P, base.T, n, stream(key, "r")),
        np.eye(len(P))[0],
        None,
    )
