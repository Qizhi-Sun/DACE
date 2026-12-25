import os
from pathlib import Path

import numpy as np
import torch

from dace import banks
from dace import checkpoints as store
from dace.engine import Game, uniform_policy
from dace.experiment import config, json_file, locked_config, stream
from dace.population import _Population
from dace.ppo import Rollout, _train
from experiments.history import MatchSampler
from experiments.joint import Expansion, Pool

ROOT = Path("outputs_study")
DEV = (901, 902)
SEEDS = tuple(range(1101, 1106))


def settings(smoke):
    return dict(
        version=1,
        smoke=smoke,
        warm=2 if smoke else 100,
        blocks=2 if smoke else 51,
        steps=512 if smoke else 100000,
        samples=128 if smoke else 16384,
        pilot=64 if smoke else 2048,
        check=256 if smoke else 65536,
        repeats=1 if smoke else 2,
        seeds=[9901] if smoke else list(DEV + SEEDS),
        games=["leduc_poker"],
        audit_count=2 if smoke else 6,
        eval_matches=2 if smoke else 128,
    )


def context(root, seed, spec, seat=0):
    torch.set_num_threads(1)
    cfg = config(Path("configs/leduc.yaml"))
    cfg.update(
        device="cpu",
        torch_threads=1,
        seed=seed,
        relative_reward="signed",
        exact_payoffs=False,
        risk_grid=[0.025],
        output_root=str(root / "banks" / str(seat)),
        game_params={"starting_player": 1} if seat else {},
        warmstart_br_rounds=spec["warm"],
        br_steps=spec["steps"],
        payoff_eval_episodes=spec["samples"],
        bank_instances=8,
        context=dict(
            cfg["context"],
            label_episodes=4096,
            horizon=64,
            prefixes=[0, 1, 2, 4, 8, 16, 24, 31, 47, 63],
        ),
    )
    if spec["smoke"]:
        cfg.update(bank_ppo_steps=128, bank_dqn_steps=64, bank_cfr_iterations=2)
        cfg["context"].update(
            matches=2,
            horizon=4,
            prefixes=[0, 1, 3],
            epochs=1,
            ensemble=1,
            label_episodes=32,
            continuations=2,
        )
        cfg["ppo"].update(rollout=256, minibatch=128, epochs=1)
    game = Game(cfg["game"], cfg["game_params"])
    return Expansion(MatchSampler(game), cfg, spec)


def warm_path(root, seed, seat):
    return root / f"s{seed}" / f"warm{seat}"


def warm(root, seed, spec, seat):
    t = context(root, seed, spec, seat)
    game = t.sim.game
    folder = warm_path(root, seed, seat)
    locked_config(folder, t.cfg)
    _, T = banks.build_bank(game, t.cfg, seed, "target")
    pop = _Population(game, t.cfg, seed, folder, rollout_factory=t.factory)
    pop.warm(T, None)
    assert pop.snap["total_br_steps"] == 2 * spec["warm"] * t.steps and len(T) == 17


def initial(root, seed, spec, seat=0):
    t = context(root, seed, spec, seat)
    folder = warm_path(root, seed, seat)
    rec = store.read(folder / "checkpoints" / f"{spec['warm']:04}.json")
    P, Q, T = store.groups(folder, rec)
    with np.load(folder / rec["matrices"]) as z:
        S = Pool(
            P, Q, T, z["M"], z["R"], np.array(rec["anchor"]), z["M_var"] / z["M_count"]
        )
    assert len(S.P) == len(S.Q) == spec["warm"] + 1 and len(T) == 17
    return S, t


def selfplay(root, seed, spec, trial):
    t = context(root, seed, spec)
    folder = root / f"s{seed}" / f"t{trial}" / "selfplay"
    folder.mkdir(parents=True, exist_ok=True)
    state = {}
    steps = 2 * t.steps
    size = spec["warm"] + spec["blocks"]
    # A committed optimizer checkpoint includes its index. Orphan policy files are overwritten.
    last = folder / "continue.pt"
    start = 0
    if last.exists():
        start, state = torch.load(last, weights_only=True, map_location="cpu")
    for i in range(start, size):
        key = stream(seed, "study-sp", trial, i)
        a, stats = _train(
            t.sim.game,
            [],
            None,
            None,
            steps,
            key,
            t.cfg,
            f"sp-{i}",
            None,
            rollout_factory=Rollout,
            continuation=state,
        )
        if stats["actual_steps"] != steps:
            raise ArithmeticError("Selfplay budget")
        reg = {}
        store.register(folder, reg, [a])
        json_file(
            folder / f"{i:03}.json",
            dict(registry=reg, steps=steps, total=(i + 1) * steps, name=a.policy_id),
        )
        torch.save((i + 1, state), folder / "pending.pt")
        os.replace(folder / "pending.pt", last)
        print("selfplay", seed, trial, i + 1, flush=True)


def snapshots(folder, game, spec):
    P = [uniform_policy(game, "sp-start")]
    for i in range(spec["warm"] + spec["blocks"]):
        rec = store.read(folder / f"{i:03}.json")
        assert rec["steps"] == 2 * spec["steps"]
        P.extend(store.load_actors(folder, rec, [rec["name"]]))
    return P
