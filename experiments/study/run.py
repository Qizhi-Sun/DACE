"""Queue with atomic per-stage receipts, independent workers and resumable panels."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from dace.experiment import json_file, lock, locked_config

from .setup import DEV, ROOT, settings


def execute(root, spec, name, seed, trial):
    from . import setup

    folder = root / f"s{seed}" / f"t{trial}"
    if name in ("warm", "mirror"):
        setup.warm(root, seed, spec, int(name == "mirror"))
    elif name == "sp":
        setup.selfplay(root, seed, spec, trial)
    elif name == "reference":
        from .reference import run

        run(folder, setup.context(root, seed, spec), seed, trial)
    else:
        from .train import load_sets, train

        if name == "expand":
            train(root, seed, trial, spec)
        elif name == "offline":
            from .offline import run

            run(root, seed, trial, spec, load_sets(root, seed, trial, spec))
        elif name == "online":
            from .online import run

            run(
                root,
                seed,
                trial,
                spec,
                load_sets(root, seed, trial, spec, online_only=True),
            )
        elif name in ("select", "report"):
            from .report import report, select

            (select if name == "select" else report)(root, spec)
        else:
            raise ValueError(name)


def jobs(spec):
    items = {}
    for seed in spec["seeds"]:
        for trial in range(spec["repeats"]):

            def add(name, *parents):
                key = (name, seed, trial)
                items[key] = [
                    (p, seed, 0 if p in ("warm", "mirror") else trial) for p in parents
                ]

            if trial == 0:
                add("warm")
            add("sp")
            if trial == 0:
                add("mirror")
            add("expand", "warm", "mirror")
            add("reference")
            add("offline", "expand", "sp", "reference")
            add("online", "offline")
    dev = [k for k in items if k[0] == "offline" and (spec["smoke"] or k[1] in DEV)]
    items["select", 0, 0] = dev
    for j in items:
        if j[0] == "offline" and j not in dev:
            items[j].append(("select", 0, 0))
    items["report", 0, 0] = [k for k in items if k[0] in ("online", "select")]
    return items


def keyname(job):
    return "%s_%s_%s" % job


def runqueue(root, spec, workers, part, *, graph=None, module="experiments.study.run",
             gpu_jobs=("expand", "online")):
    work = jobs(spec) if graph is None else graph
    first = {"warm", "mirror", "sp"}

    def included(j):
        group = (
            "prepare"
            if j[0] in first
            else "reference"
            if j[0] == "reference"
            else "study"
        )
        return part == "all" or group == part

    def done(j):
        return (root / "receipts" / f"{keyname(j)}.json").exists()

    todo = [j for j in work if included(j) and not done(j)]
    # Lock development parameters as soon as both development seeds are ready.
    todo.sort(key=lambda j: j[0] != "select")

    def start(j):
        path = root / "logs" / keyname(j)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            module,
            "--job",
            *map(str, j),
        ]
        if spec["smoke"]:
            cmd.append("--smoke")
        env = os.environ.copy()
        cards = [x.strip() for x in env.get("DACE_GPUS", "").split(",") if x.strip()]
        if cards and j[0] in gpu_jobs:
            idx = (j[1] * spec["repeats"] + j[2]) % len(cards)
            env["CUDA_VISIBLE_DEVICES"] = cards[idx]
            env["DACE_ACCELERATOR"] = "cuda:0"
        with path.with_suffix(".log").open("a", encoding="utf8") as log:
            return subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=env
            ).returncode

    active = {}
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while todo or active:
            for job, f in list(active.items()):
                if not f.done():
                    continue
                del active[job]
                if f.result() or not done(job):
                    failed.append(job)
                    json_file(root / f"failed_{part}.json", failed)
                    print("FAILED", job, flush=True)
                else:
                    print("complete", job, flush=True)
            for job in list(todo):
                if len(active) >= workers:
                    break
                if all(done(p) for p in work[job]):
                    todo.remove(job)
                    active[job] = pool.submit(start, job)
                    print("start", job, flush=True)
            json_file(
                root / f"status_{part}.json",
                dict(
                    pid=os.getpid(),
                    running=list(active),
                    pending=todo,
                    failed=failed,
                    stamp=time.time(),
                ),
            )
            if (
                not active
                and todo
                and (part != "study" or all(done(k) for k in work if not included(k)))
            ):
                raise RuntimeError(f"Blocked jobs: {todo}")
            if active or todo:
                time.sleep(1 if spec["smoke"] else 8)
    if failed:
        raise RuntimeError(failed)
    json_file(
        root / f"complete_{part}.json", dict(jobs=len([j for j in work if included(j)]))
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--job", nargs=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--part", choices=["all", "prepare", "study", "reference"], default="all"
    )
    args = ap.parse_args()
    spec = settings(args.smoke)
    root = ROOT / ("smoke" if args.smoke else "long")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with lock(root / ".config.lock"):
        locked_config(root, spec)
    if args.job:
        name, s, t = args.job
        j = (name, int(s), int(t))
        if j not in jobs(spec):
            raise ValueError(j)
        path = root / "receipts" / f"{keyname(j)}.json"
        with lock(path.with_suffix(".lock")):
            if not path.exists():
                execute(root, spec, *j)
                json_file(path, dict(job=j, complete=True))
    else:
        with lock(root / f".{args.part}.lock"):
            runqueue(root, spec, args.workers, args.part)
