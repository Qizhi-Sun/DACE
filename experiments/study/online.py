"""On-policy deployment. No test identities, future cards or exact payoff oracle for the player."""

import os

import numpy as np
import pandas as pd
import torch

from dace import banks
from dace.context import load_context, train_context
from dace.experiment import json_file, stream
from dace.lp import PayoffLP, nash
from experiments.history import advance, predict
from experiments.leduc import actions
from experiments.paired import csv

from .setup import snapshots


class Swap:
    def __init__(self, p):
        self.p = p

    def batch_probs(self, obs, masks):
        flipped = obs.copy()
        flipped[:, :2] = obs[:, 1::-1]
        return self.p.batch_probs(flipped, masks)


def models_for(folder, S, t, key, seed):
    game = t.sim.game
    # Bank generation retains the common CPU configuration and seed lineage.
    cfg = dict(t.cfg, device=os.environ.get("DACE_ACCELERATOR", t.cfg["device"]))
    print("history", folder.name, cfg["device"], flush=True)
    if (folder / "context.pt").exists():
        return load_context(game, S.P, cfg, folder)
    train, val = [
        banks.build_bank(game, t.cfg, seed, split)[0] for split in ("train", "val")
    ]
    return train_context(game, S.P, S.M, train, val, cfg, key, folder)


def softmax(z):
    w = np.exp(z - z.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


@torch.inference_mode()
def match(
    S,
    t,
    models,
    mode,
    rivals,
    seed,
    count,
    horizon,
    *,
    templates=None,
    mix=None,
    attack=None,
    fit=False,
    solver=None,
    selector=None,
):
    sim = t.sim
    sim.cache = [None, None]
    rng = np.random.default_rng(stream(seed, "actor"))
    alt = np.random.default_rng(stream(seed, "opponent"))
    if solver is None:
        solver = PayoffLP((S.p @ S.M - S.M).T, 0.025)
    states = [m.initial(count) for m in models]
    live = mode in ("lp", "argmax", "specialist")
    if selector is not None:
        if mode != "lp":
            raise ValueError("A frozen LP selector requires lp mode")
        selector.reset(count)
    static = solver.solve(S.R.mean(1)) if mode in ("static", "same-start") else S.p
    if mode == "native":
        static = nash(S.M)[0]
    if mode == "sp":
        static = np.eye(len(S.P))[-1]
    if mode in ("specialist", "exp3"):
        options = np.stack([solver.solve(r) for r in S.R.T])
        logw = np.zeros((count, len(options)))
    if templates:
        games = [g.start(stream(seed, "switch", i)) for i, g in enumerate(templates)]
        ids = {p.policy_id: i for i, p in enumerate(rivals)}
    rewards = []
    opp = []
    pressure = []
    history = []
    prev = np.zeros(count, dtype=int)
    for h in range(horizon):
        if mode == "exp3":
            distribution = 0.9 * softmax(logw) + 0.1 / len(options)
            draw = actions(distribution.cumsum(1), rng.random(count))
            X = options[draw]
        elif not h or not live:
            X = np.broadcast_to(
                S.p if h == 0 and mode == "same-start" else static, (count, len(S.p))
            )
        else:
            # Bound peak memory on 56 x 128 concurrent histories.
            c = np.vstack(
                [
                    predict(models, [z[i : i + 256] for z in states])
                    for i in range(0, count, 256)
                ]
            )
            if selector is not None:
                X = selector.select(c)
            elif mode == "lp":
                X = np.stack([solver.solve(row) for row in c])
            elif mode == "specialist":
                X = options[(c @ options.T).argmax(1)]
            else:
                X = np.eye(len(S.P))[c.argmax(1)]
        chosen = actions(X.cumsum(1), rng.random(count))
        if templates:
            other = np.array([ids[g.policy.policy_id] for g in games])
        elif attack is not None:
            # A rival can react to the previous settlement and match phase only.
            state = 3 * (4 * h // horizon) + prev
            probs = softmax(attack[state])
            other = actions(probs.cumsum(1), alt.random(count))
            if fit:
                history.append((state, other, probs))
        else:
            other = alt.choice(len(rivals), size=count, p=mix)
        event, last, reward = sim.play(
            (S.P, rivals),
            (chosen, other),
            np.random.default_rng(stream(seed, "deal", h)),
        )
        if live:
            states = advance(models, states, event, last, chosen, reward)
        if selector is not None:
            selector.observe(event, last)
        if templates:
            for i, g in enumerate(games):
                g.update(event[i, : last[i] + 1], reward[i])
        if mode == "exp3":
            idx = np.arange(count)
            logw[idx, draw] += (
                0.1 * (1 + reward) / (2 * len(options) * distribution[idx, draw])
            )
        prev = 1 + np.sign(reward).astype(int)
        rewards.append(reward)
        opp.append(other)
        pressure.append(((S.p - X) @ S.M).max(1))
    rewards = np.stack(rewards)
    if fit:
        returns = -rewards[::-1].cumsum(0)[::-1]
        for h, (state, other, probs) in enumerate(history):
            grad = -probs
            grad[np.arange(count), other] += 1
            advantage = returns[h] - returns[h].mean()
            np.add.at(attack, state, grad * advantage[:, None] / count)
    return rewards, np.stack(opp), np.stack(pressure)


def attack_test(folder, S, t, models, key, horizon, count, mode):
    path = folder / f"attack-{mode}.npy"
    budget = t.steps
    if path.exists():
        weights = np.load(path)
    else:
        weights = np.zeros((12, len(S.Q)))
        remaining = budget
        while remaining >= 2 * horizon:
            batch = min(64, remaining // horizon)
            match(
                S,
                t,
                models,
                mode,
                S.Q,
                stream(key, "attack", remaining),
                batch,
                horizon,
                attack=weights,
                fit=True,
            )
            remaining -= batch * horizon
        np.save(path, weights)
        json_file(path.with_suffix(".json"), dict(decisions=budget - remaining))
    result = []
    for m in (mode, "anchor"):
        r, _, _ = match(
            S,
            t,
            models,
            m,
            S.Q,
            stream(key, "attack-test"),
            count,
            horizon,
            attack=weights,
        )
        result.append(r.sum(0))
    return dict(
        mode=mode,
        match_return=result[0].mean(),
        anchor_return=result[1].mean(),
        match_loss=(result[1] - result[0]).mean(),
    )


def run(root, seed, trial, spec, data):
    sets, t, mt = data
    folder = root / f"s{seed}" / f"t{trial}" / "online"
    folder.mkdir(parents=True, exist_ok=True)
    key = stream(seed, "matches", trial)
    horizon = 4 if spec["smoke"] else 64
    count = spec["eval_matches"]
    templates, rivals = banks.build_bank(t.sim.game, t.cfg, seed, "test")
    games = [g for g in templates for _ in range(count)]
    sp = snapshots(folder.parent / "selfplay", t.sim.game, spec)[-1]
    # Use a single dummy objective for fixed self-play. No anchor or LP asset is added.
    from experiments.joint import Pool

    sets["sp"] = Pool(
        [sp], [], [], np.zeros((1, 1)), np.zeros((1, 1)), np.ones(1), None
    )
    records = []
    head = []
    stress = []
    for name in ("C", "nash", "psd", "sp", "mirror"):
        S = sets[name]
        tr = mt if name == "mirror" else t
        models = [] if name == "sp" else models_for(folder / name, S, tr, key, seed)
        if name == "mirror":
            modes = []
        elif name == "sp":
            modes = ["sp"]
        else:
            modes = [
                "static",
                "same-start",
                "lp",
                "specialist",
                "argmax",
                "exp3",
                "native",
            ]
            if name == "C":
                modes.append("anchor")
        for mode in modes:
            dst = folder / f"{name}-{mode}.npz"
            if dst.exists():
                with np.load(dst) as d:
                    r, other, pressure = d["reward"], d["other"], d["pressure"]
            else:
                r, other, pressure = match(
                    S,
                    tr,
                    models,
                    mode,
                    rivals,
                    key,
                    len(games),
                    horizon,
                    templates=games,
                )
                np.savez_compressed(dst, reward=r, other=other, pressure=pressure)
            for j, g in enumerate(templates):
                ix = slice(j * count, (j + 1) * count)
                for h in [4, 8, 16, 32, 64]:
                    if h > horizon:
                        continue
                    records.append(
                        dict(
                            pool=name,
                            mode=mode,
                            family=g.family,
                            identity=g.identity,
                            h=h,
                            reward=r[:h, ix].mean(),
                            from_second=r[1:h, ix].mean(),
                            pool_loss=pressure[:h, ix].mean(),
                        )
                    )
                if g.kind != "fixed":
                    hands, ids = np.where(other[1:, ix] != other[:-1, ix])
                    for lag in (1, 4, 8):
                        ok = hands + lag < horizon
                        if not ok.any():
                            continue
                        records.append(
                            dict(
                                pool=name,
                                mode=mode,
                                family=g.family,
                                identity=g.identity,
                                h=-lag,
                                reward=r[hands[ok] + lag, ids[ok] + ix.start].mean(),
                                events=ok.sum(),
                            )
                        )
            print("online", name, mode, flush=True)
        if name in ("C", "mirror"):
            N = sets["nash"]
            x, y, _ = nash(N.M)
            for rival, P, mix in [
                ("sp", [sp], np.ones(1)),
                ("nash", N.Q if name == "C" else N.P, y if name == "C" else x),
            ]:
                if name == "mirror":
                    P = [Swap(a) for a in P]
                for mode in ("lp", "static", "anchor"):
                    r, _, _ = match(
                        S,
                        tr,
                        models,
                        mode,
                        P,
                        stream(key, "head"),
                        count,
                        horizon,
                        mix=mix,
                    )
                    for h in [4] if spec["smoke"] else [32, 64]:
                        head.append(
                            dict(
                                seat=name,
                                rival=rival,
                                mode=mode,
                                h=h,
                                reward=r[:h].mean(),
                            )
                        )
        if name == "C":
            for mode in ("lp", "static", "argmax", "specialist", "exp3"):
                stress.append(
                    attack_test(folder, S, tr, models, key, horizon, count, mode)
                )
    for label, rows in [("matches", records), ("head", head), ("stress", stress)]:
        csv(folder.parent / (label + ".csv"), pd.DataFrame(rows))
