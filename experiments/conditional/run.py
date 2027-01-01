"""Fixed protocol and resumable job graph for the conditional opponent study."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from dace.experiment import json_file, lock, locked_config
from experiments.study import setup
from experiments.study.run import keyname, runqueue

ROOT = Path("outputs_conditional")
BASELINES = ("C", "U2", "nash", "psd", "uniform", "anytime")
TREATMENTS = ("dual", "shuffle", "equal", "adaptive", "switch")
ARMS = BASELINES + TREATMENTS


def protocol(smoke=False):
    spec = setup.settings(smoke)
    spec.update(
        version=1,
        seeds=[9921] if smoke else list(range(1201, 1206)),
        arms=list(ARMS),
        beta=0.5,
        risk=0.025,
        rounds=2 if smoke else 6,
        hands=50000 if smoke else 4000000,
        auxiliary=0.050,
        final_round=1 if smoke else 34,
        coverage_quota=0 if smoke else 5,
    )
    return spec


def jobs(spec):
    graph = {}
    for seed in spec["seeds"]:
        graph["warm", seed, 0] = []
    for trial in range(spec["repeats"]):
        for seed in spec["seeds"]:
            graph["sp", seed, trial] = []
    for trial in range(spec["repeats"]):
        for seed in spec["seeds"]:
            for name in ARMS:
                graph[name, seed, trial] = [("warm", seed, 0)]
            graph["evaluate", seed, trial] = [(a, seed, trial) for a in (*ARMS, "sp")]
            graph["online", seed, trial] = [("evaluate", seed, trial)]
    graph["report", 0, 0] = [j for j in graph if j[0] == "online"]
    return graph


def execute(root, spec, name, seed, trial):
    if name == "warm":
        setup.warm(root, seed, spec, 0)
    elif name == "sp":
        setup.selfplay(root, seed, spec, trial)
    elif name in ARMS:
        from .expand import train

        train(root, spec, name, seed, trial)
    else:
        from . import evaluate

        getattr(evaluate, name)(root, spec, seed, trial)


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--job", nargs=3)
    ap.add_argument("--part", choices=("all", "prepare", "study"), default="all")
    return ap.parse_args()


def dispatch(args, root, spec, graph, worker, module, *, gpu_jobs=("psd", "online")):
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with lock(root / ".config.lock"):
        locked_config(root, spec)
    if args.job:
        name, s, t = args.job
        j = (name, int(s), int(t))
        path = root / "receipts" / (keyname(j) + ".json")
        with lock(path.with_suffix(".lock")):
            if not path.exists():
                if any(
                    not (root / "receipts" / (keyname(p) + ".json")).exists()
                    for p in graph[j]
                ):
                    raise RuntimeError("Missing dependency")
                worker(root, spec, *j)
                json_file(path, dict(job=j, complete=True))
    else:
        with ExitStack() as locks:
            if args.part != "study":
                locks.enter_context(lock(root / ".queue.lock"))
            if args.part != "prepare":
                locks.enter_context(lock(root / ".study.lock"))
            runqueue(
                root,
                spec,
                args.workers,
                args.part,
                graph=graph,
                module=module,
                gpu_jobs=gpu_jobs,
            )


def main():
    args = arguments()
    spec = protocol(args.smoke)
    root = ROOT / ("smoke" if args.smoke else "long")
    dispatch(args, root, spec, jobs(spec), execute, "experiments.conditional.run")


if __name__ == "__main__":
    main()
