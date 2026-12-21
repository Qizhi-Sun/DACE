"""Batched on-policy GRU evaluation with common random numbers, no future information."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import time

import numpy as np
import pandas as pd
import torch

from dace import banks, checkpoints as store
from dace.context import load_context
from dace.experiment import file_hash, lock, locked_config, stream
from dace.lp import PayoffLP, padded_anchor, solve_batch
from experiments.ablation import BASE, BUDGET, ROOT, SEEDS, inputs
from experiments.leduc import LeducSampler, actions
from experiments.paired import SCALE, coverage, csv, frozen_scores

HORIZONS = (8, 16, 32, 64)
ONLINE_GRID = (0.015, 0.025, 0.04)


class MatchSampler(LeducSampler):
    """Same pre-action observations and settlement as engine.play, one hidden actor per hand."""

    def __init__(self, game):
        super().__init__(game)
        self.visible = {}
        self.cache = [None, None]

    def play(self, players, chosen, rng):
        game = self.game
        count = len(chosen[0])
        nodes = np.zeros(count, dtype=int)
        events = np.zeros((count, game.game.max_game_length(), game.feature_dim), np.float32)
        length = np.zeros(count, dtype=int)
        while True:
            turn = self.turn[nodes]
            live = np.flatnonzero(turn != -2)
            if len(live) == 0:
                break
            u = rng.random(count)
            act = np.zeros(count, dtype=int)
            for side in (-1, 0, 1):
                ix = np.flatnonzero(turn == side)
                if not len(ix):
                    continue
                parent = nodes[ix]
                if side == -1:
                    act[ix] = actions(self.chance[parent], u[ix])
                    continue
                info = self.info[parent]
                if self.cache[side] is None or self.cache[side].shape[1] <= info.max():
                    self.cache[side] = np.stack([self.table(p, side) for p in players[side]])
                act[ix] = actions(self.cache[side][chosen[side][ix], info], u[ix])
                for v in np.unique(parent):
                    if v not in self.visible:
                        self.visible[v] = game.observe_state(self.states[v], 0)
                events[ix, length[ix], : game.obs_dim] = np.stack([self.visible[v] for v in parent])
                events[ix, length[ix], game.obs_dim + side * game.n_actions + act[ix]] = 1
                events[ix, length[ix], -4 + side] = 1
                length[ix] += 1
            nodes[live] = self.step(nodes[live], act[live])
        rewards = self.reward[nodes]
        last = length - 1
        events[np.arange(count), last, -2] = rewards
        events[np.arange(count), last, -1] = 1
        return events[:, : length.max()], last, rewards


def advance(models, states, events, last, ids, returns):
    device = models[0].device
    e = torch.as_tensor(events, device=device)
    idx = torch.as_tensor(ids, device=device)
    end = torch.as_tensor(last, device=device)
    rewards = torch.as_tensor(returns, dtype=torch.float32, device=device)[:, None]
    result = []
    for m, z in zip(models, states, strict=True):
        out, _ = m.episode(m.step_net(e))
        features = torch.cat(
            [out[torch.arange(len(e), device=device), end], m.embedding(idx), rewards], dim=-1
        )
        result.append(m.match(features[:, None], z[None])[1][0])
    return result


def predict(models, states):
    return torch.stack([m.predict(z) for m, z in zip(models, states, strict=True)]).mean(0).cpu().numpy()


def schedule():
    yield "anchor", 0.0
    yield "argmax", 0.0
    yield "uniform17", BUDGET
    yield "empty", BUDGET
    for eps in (BUDGET, 0.015, 0.04):
        for mode in ("static", "specialist", "lp"):
            yield mode, eps


def match_seed(seed):
    # The same trial stream is replayed for all policies, with separate match state.
    return stream(seed, "finite-history-v1")


@torch.inference_mode()
def evaluate(
    seed, mode, eps, sim, actors, rivals, templates, models, p, D, R, H, scores, repeats, horizon, pool
):
    trial = match_seed(seed)
    actor_rng = np.random.default_rng(stream(trial, "actor"))
    tests = [t for t in templates for _ in range(repeats)]
    games = [t.start(stream(trial, "switch", i)) for i, t in enumerate(tests)]
    ids = {b.policy_id: i for i, b in enumerate(rivals)}
    count = len(tests)
    state = [m.initial(count) for m in models]
    live_model = mode in ("argmax", "specialist", "lp")
    solver = PayoffLP(D, eps) if eps else None
    if mode in ("specialist", "uniform17"):
        options = np.stack([solver.solve(c) for c in R.T])
    fixed = None
    if mode == "anchor":
        fixed = p
    if mode == "static":
        fixed = solver.solve(R.mean(1))
    if mode == "uniform17":
        fixed = options.mean(0)
    if mode == "empty":
        fixed = solver.solve(predict(models, [m.initial(1) for m in models])[0])
    trace = []
    for hand in range(horizon):
        if fixed is not None or hand == 0:
            X = np.broadcast_to(p if fixed is None else fixed, (count, len(p)))
        else:
            c = predict(models, state)
            if mode == "lp":
                parts = np.array_split(c, max(1, len(c) // 96))
                X = np.vstack(list(pool.map(solve_batch, repeat(D), repeat(eps), parts)))
            elif mode == "specialist":
                X = options[(c @ options.T).argmax(1)]
            else:
                X = np.eye(len(p))[c.argmax(1)]
        chosen = actions(X.cumsum(axis=1), actor_rng.random(count))
        other = np.array([ids[g.policy.policy_id] for g in games])
        event, last, reward = sim.play(
            (actors, rivals), (chosen, other), np.random.default_rng(stream(trial, "deal", hand))
        )
        if live_model:
            state = advance(models, state, event, last, chosen, reward)
        for i, g in enumerate(games):
            g.update(event[i, : last[i] + 1], reward[i])
        # Evaluation-only data; neither the realised rival nor these values enter the predictor.
        expected = np.einsum("ij,ij->i", X, scores[other])
        pressure = (X @ H.T).max(1)
        trace.append(np.stack((reward, expected, pressure, chosen, other), axis=1))
    return np.stack(trace)


def test_bank(game, cfg, seed):
    # Fail before build_bank can train a missing opponent.
    import hashlib
    import json

    params = (
        str(game.game),
        cfg["bank_instances"],
        cfg["bank_ppo_steps"],
        cfg["bank_dqn_steps"],
        cfg["bank_cfr_iterations"],
        cfg["ppo"],
        cfg["device"],
    )
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    folder = BASE.parent / "_banks" / str(seed) / digest / "test"
    for i in range(8):
        for suffix in ("ppo.pt", "dqn.pt", "mccfr.npz"):
            name = f"test-{stream(seed, 'bank', 'test', i)}-{suffix}"
            if not (folder / name).exists():
                raise FileNotFoundError(folder / name)
    return banks.build_bank(game, cfg, seed, "test")


def run(seed, folder, repeats, horizon, device, methods, pool):
    from dace.experiment import config

    game, cfg, P, _, _, M, R, p = inputs(seed, 406)
    p = padded_anchor(p, len(P))
    M = coverage(seed, M)
    D = (p @ M - M).T
    models = load_context(game, P, dict(cfg, device=device), BASE / str(seed))
    templates, rivals = test_bank(game, config(BASE / str(seed) / "config_resolved.yaml"), seed)
    gains = np.stack(
        [
            np.load(SCALE / "review" / "paper" / "samples" / f"{seed}_{b.policy_id}.npz")["gains"][1]
            for b in rivals
        ]
    )
    _, H, _ = frozen_scores(seed)
    sim = MatchSampler(game)
    # Restore the paired baseline so the conditional score is an absolute return.
    # Adaptive opponents can visit different states against each algorithm.
    baselines = [
        sim.draw(P, p, b, stream(seed, "paper-fixed-v1", b.policy_id, "evaluate"), 32768).mean()
        for b in rivals
    ]
    scores = gains + np.asarray(baselines)[:, None]
    frames = []
    for mode, eps in schedule():
        if methods and mode not in methods:
            continue
        path = folder / str(seed) / f"{mode}_{int(1000 * eps):03}.npz"
        if not path.exists():
            print("start", seed, mode, eps, flush=True)
            start = time.time()
            trace = evaluate(
                seed,
                mode,
                eps,
                sim,
                P,
                rivals,
                templates,
                models,
                p,
                D,
                R,
                H,
                scores,
                repeats,
                horizon,
                pool,
            )
            store.save_matrices(path, dict(trace=trace))
            print("done", seed, mode, eps, round(time.time() - start, 1), flush=True)
        with np.load(path) as data:
            trace = data["trace"]
        assert trace.shape == (horizon, len(templates) * repeats, 5)
        # H contains sampled actor differences. Where the decision is p0 by design,
        # its loss against itself is zero, without estimating it from those rows.
        if mode == "anchor":
            trace[:, :, 2] = 0.0
        elif mode in ("argmax", "specialist", "lp"):
            trace[0, :, 2] = 0.0
        for h in HORIZONS:
            if h > horizon:
                continue
            t = trace[:h]
            frames.append(
                pd.DataFrame(
                    dict(
                        seed=seed,
                        mode=mode,
                        epsilon=eps,
                        horizon=h,
                        opponent=np.repeat([t.identity for t in templates], repeats),
                        family=np.repeat([t.family for t in templates], repeats),
                        trial=np.tile(np.arange(repeats), len(templates)),
                        reward=t[:, :, 0].mean(0),
                        conditional=t[:, :, 1].mean(0),
                        risk=t[:, :, 2].mean(0),
                        peak=t[:, :, 2].max(0),
                        over=(t[:, :, 2] > BUDGET).mean(0),
                    )
                )
            )
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--methods", nargs="+", choices=sorted(set(k for k, _ in schedule())))
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = ROOT / ("history_check" if args.smoke else "history")
    n, h = (1, 8) if args.smoke else (16, 64)
    seed = args.seed
    sub = folder / str(seed)
    with lock(sub / ".lock"):
        locked_config(
            sub,
            dict(
                seed=seed,
                repeats=n,
                horizon=h,
                protocol="v2",
                device=args.device,
                model=file_hash(BASE / str(seed) / "context.pt"),
                matrix=file_hash(SCALE / str(seed) / "coverage/stage_408.json"),
            ),
        )
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            runs = run(seed, folder, n, h, args.device, args.methods, pool)
        if not args.methods:
            csv(sub / "matches.csv", runs)


if __name__ == "__main__":
    main()
