"""Evaluation only: freezes mixtures before scoring or training independent attacks."""

import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from dace.experiment import stream
from dace.lp import nash
from experiments.conditional.solver import RiskLP
from experiments.paired import csv
from .arena import sample
from .population import read, save, frozen


class History(nn.Module):
    def __init__(self, width, size):
        super().__init__()
        self.rnn = nn.GRU(width, 64, batch_first=True)
        self.out = nn.Linear(64, size)

    def forward(self, x, state=None):
        y, state = self.rnn(x, state)
        return self.out(y), state


def fit(game, S, rivals, key, device):
    """Next-episode reward labels from a separate stream. Test identities never enter."""
    cfg = game.spec
    rng = np.random.default_rng(key)
    p, q = len(S.P), len(rivals)
    T = cfg["horizon"]
    labels = game.matrix(S.P, rivals, cfg["confirm"], stream(key, "labels")).T
    n = cfg["histories"]
    track = np.repeat(rng.integers(q, size=(n, 1)), T, axis=1)
    cut = rng.integers(1, T, size=n)
    change = (np.arange(n) % 2 == 0)[:, None] & (np.arange(T) >= cut[:, None])
    track = np.where(change, rng.integers(q, size=(n, 1)), track)
    choice = rng.integers(p, size=(n, T))
    choice[:, 0] = rng.choice(p, size=n, p=S.p)
    events = []
    for j in range(0, n * T, 4096):
        ids = [v.ravel()[j : j + 4096] for v in (choice, track)]
        _, event, _ = game.play([S.P, rivals], ids, rng, history=True)
        events.append(np.column_stack([event, np.eye(p)[ids[0]]]))
    x = torch.tensor(
        np.concatenate(events).reshape(n, T, -1), dtype=torch.float32, device=device
    )
    target = torch.tensor(labels[track[:, 1:]], dtype=torch.float32, device=device)
    torch.manual_seed(key)
    model = History(x.shape[2], p).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(cfg["history_epochs"]):
        for batch in np.array_split(rng.permutation(n), max(1, n // 64)):
            pred, _ = model(x[batch, :-1])
            loss = (pred - target[batch]).square().mean()
            if not torch.isfinite(loss):
                raise ArithmeticError("GRU output")
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def matches(game, S, model, solver, rivals, key, mode, device):
    cfg = game.spec
    T, repeat = cfg["horizon"], cfg["matches"]
    n = len(rivals) * repeat
    base = np.repeat(np.arange(len(rivals)), repeat)
    start = np.tile(base, 4)
    alt = (start + 1) % len(rivals)
    ix = np.repeat(np.arange(4), n)
    rivals = [*rivals, game.rule(1)]
    static = solver.solve(S.R.mean(1))
    state = None
    pred = None
    payoff = []
    rng = np.random.default_rng(key)
    for h in range(T):
        antagonist = np.where(
            ((ix == 1) & (h >= T // 2)) | ((ix == 2) & (h >= T // 4)), alt, start
        )
        if h < T // 4:
            antagonist[ix == 3] = len(rivals) - 1
        if mode == "native":
            x = np.eye(len(S.P))[-1] if cfg["arm"] == "sp" else nash(S.M)[0]
        elif mode == "anchor" or (h == 0 and mode != "static"):
            x = S.p
        elif mode == "lp":
            x = np.stack([solver.solve(c) for c in pred])
        else:
            x = static
        x = np.broadcast_to(x, (len(start), len(S.P)))
        chosen = sample(x, rng.random(len(start)))
        r, event, native = game.play(
            [S.P, rivals],
            [chosen, antagonist],
            np.random.default_rng(stream(key, "play", h)),
            history=True,
        )
        payoff.append(
            np.column_stack([r, native]).reshape(4, len(rivals) - 1, repeat, 3)
        )
        if mode == "lp":
            obs = np.column_stack([event, np.eye(len(S.P))[chosen]])
            y, state = model(
                torch.as_tensor(obs[:, None], dtype=torch.float32, device=device), state
            )
            pred = y[:, 0].cpu().numpy()
    rows = []
    for h in sorted({v for v in [T, 8, 32, 64] if v <= T}):
        means = np.mean(payoff[:h], axis=(0, 3))
        for j, scenario in enumerate(
            ["fixed", "half_switch", "early_switch", "random_then_test"]
        ):
            for i, (reward, r0, r1) in enumerate(means[j]):
                rows.append(
                    dict(
                        mode=mode,
                        scenario=scenario,
                        opponent=i,
                        h=h,
                        reward=reward,
                        raw_0=r0,
                        raw_1=r1,
                    )
                )
    return rows


def mixtures(game, S, key):
    cfg = game.spec
    budgets = [cfg["risk"]] if cfg["smoke"] else [cfg["risk"] * v for v in (0.5, 1, 2)]
    plans = {}
    for whole in [False, True]:
        model, _, _ = game.solve(S, None, key, whole)
        for risk in budgets:
            lp = RiskLP(model.loss, risk, model.extra, cfg["beta"])
            plans["whole" if whole else "switch", risk] = lp.batch(S.R)[0]
        if not whole:
            saved = (model.loss, model.extra)
    if cfg["arm"] in ("nash", "sp"):
        mix = nash(S.M)[0] if cfg["arm"] == "nash" else np.eye(len(S.P))[-1]
        plans["native", 0.0] = np.tile(mix, (len(S.T), 1))
    return plans, saved


def audit(game, S, plans, key, folder):
    cfg = game.spec
    X = plans["switch", cfg["risk"]]
    attacks = []
    for j in range(cfg["attacks"]):
        for branch in ("anchor", "response", "relative"):
            path = folder / f"{branch}_{j}.pkl"
            if not path.exists():
                q = S.p if branch == "anchor" else X.mean(0)
                b, _ = game.train(
                    1,
                    S.P,
                    q,
                    stream(key, "attack", branch, j),
                    cfg["steps"],
                    relative=S.p if branch == "relative" else None,
                )
                save(path, b)
            attacks.append(read(path))
    attack = game.matrix(S.P, attacks, cfg["confirm"], stream(key, "holdout"))
    scoring = game.matrix(S.P, S.T, cfg["confirm"], stream(key, "target"))
    native = game.matrix(S.P, S.T, cfg["confirm"], stream(key, "target"), raw=True)
    rows = []
    for (solver, epsilon), x in plans.items():
        dif = x - S.p
        measured = (-dif @ attack).max(1)
        approx = (S.p @ attack).min() - (x @ attack).min(1)
        if hasattr(game, "frozen_audit"):
            gain, full, exploit = game.frozen_audit(S, x)
        else:
            gain = (dif * scoring.T).sum(1)
            full = exploit = np.full(len(x), np.nan)
        raw = np.einsum("ki,ikj->kj", dif, native)
        for k in range(len(x)):
            rows.append(
                dict(
                    solver=solver,
                    budget=epsilon,
                    target=k,
                    gain=gain[k],
                    full=full[k],
                    exploit=exploit[k],
                    audit=measured[k],
                    empirical_worst_change=approx[k],
                    native_delta_0=raw[k, 0],
                    native_delta_1=raw[k, 1],
                )
            )
    return rows


def evaluate(game, folder, arm, seed):
    game.spec["arm"] = arm
    dst = folder / arm
    key = stream(seed, game.name, game.seat, "frozen")
    S = frozen(game, folder, arm, seed)
    path = dst / "frozen.pkl"
    if not path.exists():
        save(path, mixtures(game, S, stream(key, "solver")))
    plans, (loss, extra) = read(path)
    solver = RiskLP(loss, game.spec["risk"], extra, game.spec["beta"])
    print("frozen", arm, flush=True)
    meta = dict(method=arm, game=game.name, seat=game.seat, seed=seed)
    if not (dst / "scores.csv").exists():
        rows = audit(game, S, plans, key, dst)
        csv(dst / "scores.csv", pd.DataFrame(rows).assign(**meta))
    device = os.getenv("DACE_ACCELERATOR", "cpu")
    model = fit(game, S, read(folder / "history.pkl"), stream(key, "gru"), device)
    torch.save(model.cpu().state_dict(), dst / "gru.pt")
    model.to(device)
    rows = []
    modes = ["lp", "static", "same-start", "anchor"]
    if arm in ("nash", "sp"):
        modes.append("native")
    for mode in modes:
        rows.extend(
            matches(
                game, S, model, solver, read(folder / "test.pkl"), key, mode, device
            )
        )
        print("online", mode, flush=True)
    csv(dst / "online.csv", pd.DataFrame(rows).assign(**meta))
