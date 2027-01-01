"""Independent, paired trials for two OpenSpiel and three MPE2 scenarios."""

import os
from pathlib import Path
import torch
from experiments.conditional.run import arguments, dispatch
from .population import train
from .evaluate import evaluate

ARMS = ["switch", "dual", "fixed_equal", "nash", "psd", "sp"]
GAMES = {"cards": ["dice", "goof"], "particles": ["push", "tag", "adversary"]}


def protocol(family, smoke):
    mpe = family == "particles"
    return dict(
        version=1,
        family=family,
        smoke=smoke,
        seeds=[9972] if smoke else list(range(1601, 1606)),
        repeats=2,
        roles=[0, 1],
        games=GAMES[family],
        arms=ARMS,
        warm=2 if smoke else 32,
        blocks=1 if smoke else 27,
        pairs=1 if smoke else 4,
        steps=400 if smoke else 50000,
        bank_steps=200 if smoke else 30000,
        rollout=200 if smoke else (5000 if mpe else 2500),
        minibatch=100 if smoke else 500,
        epochs=1 if smoke else 4,
        samples=12 if smoke else (256 if mpe else 4096),
        confirm=24 if smoke else (1024 if mpe else 8192),
        hands=4096 if smoke else 262144,
        gate_samples=48 if smoke else 1536,
        rounds=1 if smoke else (2 if mpe else 4),
        attacks=1 if smoke else 3,
        risk=0.025,
        beta=0.5,
        horizon=4 if smoke else 64,
        histories=16 if smoke else 1024,
        history_epochs=1 if smoke else 30,
        matches=2 if smoke else 64,
    )


def jobs(spec):
    graph = {}
    for seat in spec["roles"]:
        for seed in spec["seeds"]:
            for name in spec["games"]:
                warm = (name + "-warm", seed, seat)
                graph[warm] = []
    for arm in ARMS:
        for name, seed, seat in list(graph):
            game, kind = name.split("-")
            if kind != "warm":
                continue
            block = (game + "-" + arm, seed, seat)
            graph[block] = [(name, seed, seat)]
            graph[game + "-eval_" + arm, seed, seat] = [block]
    return graph


def execute(root, spec, name, seed, seat):
    torch.set_num_threads(1)
    env, stage = name.split("-")
    print(
        "worker",
        env,
        seed,
        seat,
        stage,
        os.environ.get("DACE_ACCELERATOR", "cpu"),
        flush=True,
    )
    if spec["family"] == "cards":
        from .discrete import Discrete

        game = Discrete(env, seat, spec)
    else:
        from .particles import Particles

        game = Particles(env, seat, spec)
    folder = root / env / f"s{seed}" / f"seat{seat}"
    if stage.startswith("eval_"):
        evaluate(game, folder, stage[5:], seed)
    else:
        train(game, folder, stage, seed)


def main():
    args = arguments()
    family = os.environ["DACE_FAMILY"]
    spec = protocol(family, args.smoke)
    folder = Path(os.getenv("DACE_G6", "outputs_generalization")) / (
        family + ("_check" if args.smoke else "")
    )
    graph = jobs(spec)
    accelerators = tuple(
        {name for name, _, _ in graph if "eval_" in name or name.endswith("-psd")}
    )
    dispatch(
        args,
        folder,
        spec,
        graph,
        execute,
        "experiments.generalization.run",
        gpu_jobs=accelerators,
    )


if __name__ == "__main__":
    main()
