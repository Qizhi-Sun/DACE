"""Frozen policy populations, incremental payoff tables and stage-level restart."""
import csv
import hashlib
import io
import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from dace.engine import load_policy, payoff, save_policy, uniform_policy
from dace.experiment import METHODS, json_file, lock, standard_psro_budgets, stream, write_text
from dace.lp import nash, sequence_game_value, solve_frontier
from dace.ppo import train_br, train_selfplay
from dace.scheduler import TaskScheduler


def _read(path):
    return json.loads(path.read_text())


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def population_checkpoints(run):
    return [_read(p) for p in sorted((Path(run) / "checkpoints").glob("*.json"))]


def _version_path(version, suffix):
    return f"{int(version):04d}.{suffix}"


def _latest(run):
    checkpoints = sorted((Path(run) / "checkpoints").glob("*.json"))
    return _read(checkpoints[-1]) if checkpoints else None


def _groups(run, snap):
    assets = {}
    for key, record in snap["registry"].items():
        path = run / record["path"]
        if _digest(path) != record["sha256"]:
            raise ValueError(f"policy checksum differs for {path}")
        policy = load_policy(path)
        if policy.policy_id != key:
            raise ValueError(f"policy identity differs for {path}")
        assets[key] = policy
    return tuple([assets[i] for i in snap[name]] for name in ("P", "Q", "T"))


def load_population(run, version=None):
    run = Path(run)
    snap = _latest(run) if version is None else _read(run / "checkpoints" / _version_path(version, "json"))
    if not snap:
        raise FileNotFoundError(f"no committed population checkpoint in {run}")
    P, Q, T = _groups(run, snap)
    with np.load(run / snap["matrices"], allow_pickle=False) as data:
        M, R = data["M"], data["R"]
    return P, Q, T, M, R, snap["v_ref"]


def _frontiers(M, R, v_eff, grid):
    return [solve_frontier(M, c, v_eff - eps) for c in R.T for eps in grid]


def _frontier_link(sol, target, eps, v_eff):
    return dict(target=target, epsilon=float(eps), floor=float(v_eff - eps),
                value=sol.value, **sol.diagnostics)


def _register(run, registry, policies):
    for policy in policies:
        key = policy.policy_id
        if key in registry:
            continue
        # The id may contain path separators from externally generated target names.
        rel = Path("policies") / (_fingerprint(key) + ".pt")
        (run / rel).parent.mkdir(parents=True, exist_ok=True)
        save_policy(policy, run / rel)
        registry[key] = {"path": str(rel), "sha256": _digest(run / rel)}


def _update_tables(game, cfg, seed, P, Q, T, previous, registry):
    cache = {}
    if previous is not None:
        for tag, opponents in (("M", previous["Q_ids"]), ("R", previous["T_ids"])):
            for i, aid in enumerate(previous["P_ids"]):
                for j, bid in enumerate(opponents):
                    cache[(str(aid), str(bid))] = tuple(
                        previous[tag + suffix][i, j] for suffix in ("", "_var", "_count", "_seed")
                    )
    tables = {key + "_ids": np.asarray([p.policy_id for p in group], dtype=str)
              for key, group in [("P", P), ("Q", Q), ("T", T)]}
    for key in ("P", "Q", "T"):
        tables[key + "_hashes"] = np.array([registry[i]["sha256"] for i in tables[key + "_ids"]])
    eval_count = 0
    for tag, opponents in [("M", Q), ("R", T)]:
        shape = (len(P), len(opponents))
        arrays = [np.empty(shape, dtype=t) for t in (np.float64, np.float64, np.int64, np.uint32)]
        for i, a in enumerate(P):
            for j, b in enumerate(opponents):
                key = (a.policy_id, b.policy_id)
                if key not in cache:
                    eval_seed = stream(seed, "payoff", tag, i, j)
                    mean, var, count = payoff(game, a, b, eval_seed, cfg["payoff_eval_episodes"],
                                              exact=cfg["exact_payoffs"])
                    cache[key] = (mean, var, count, eval_seed)
                    eval_count += int(count)
                for arr, value in zip(arrays, cache[key]):
                    arr[i, j] = value
        tables.update({tag + suffix: arr for suffix, arr in zip(("", "_var", "_count", "_seed"), arrays)})
    return tables, eval_count


def _npz_save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **data)
    os.replace(f.name, path)


def _refresh(run):
    """Rebuild derived files from atomic checkpoint commits after interrupted writes."""
    snapshots = population_checkpoints(run)
    if not snapshots:
        return
    last = snapshots[-1]
    json_file(run / "population_state.json", last)
    json_file(run / "policy_registry.json", last["registry"])
    logs = (event for s in snapshots for event in s["oracle_events"])
    write_text(run / "oracle_log.jsonl", "".join(json.dumps(e, allow_nan=False) + "\n" for e in logs))
    csv_out = io.StringIO()
    fields = ["version", "stage", "block", "target", "epsilon", "floor", "value",
              "solver_status", "solver_message", "min_slack", "dual_gap", "mu_l1"]
    writer = csv.DictWriter(csv_out, fieldnames=fields)
    writer.writeheader()
    for s in snapshots:
        for row in s["frontiers"]:
            writer.writerow(dict(version=s["version"], stage=s["stage"], block=s["block"], **row))
    write_text(run / "training_frontier.csv", csv_out.getvalue())


class _Population:
    def __init__(self, game, cfg, seed, run):
        self.game, self.cfg, self.seed, self.run = game, cfg, seed, run
        snap = self.snap = _latest(run)
        self.registry = {} if not snap else snap["registry"].copy()
        self.tables = None
        if snap:
            self.P, self.Q, self.T = _groups(run, snap)
            self.scheduler = TaskScheduler.from_state(snap["scheduler"])
            with np.load(run / snap["matrices"], allow_pickle=False) as data:
                self.tables = dict(data)
        else:
            self.P, self.Q, self.T = [], [], []
            self.scheduler = None

    def refresh_tables(self):
        _register(self.run, self.registry, self.P + self.Q + self.T)
        self.tables, self.eval_count = _update_tables(
            self.game, self.cfg, self.seed, self.P, self.Q, self.T, self.tables, self.registry)

    def checkpoint(self, stage, block, reference, source, events):
        M, R = self.tables["M"], self.tables["R"]
        x, y, v = nash(M)
        if reference is None:  # internal warm cache before the common reference is known
            reference = v
        v_eff = min(reference, v)
        grid = self.cfg["risk_grid"]
        solutions = _frontiers(M, R, v_eff, grid)
        prev = self.snap
        version = prev["version"] + 1 if prev else 0
        rel = "matrices/" + _version_path(version, "npz")
        _npz_save(self.run / rel, self.tables)
        snap = dict(version=version, stage=stage, block=block,
                    n=len(self.P), m=len(self.Q), matrices=rel,
                    P=[p.policy_id for p in self.P], Q=[p.policy_id for p in self.Q],
                    T=[p.policy_id for p in self.T], registry=self.registry,
                    v_ref=reference, v_eff=v_eff, shortfall=reference-v_eff,
                    reference_source=source, v_ne=v, x_ne=x.tolist(), y_ne=y.tolist(),
                    scheduler=self.scheduler.state(),
                    payoff_evaluation_count=self.eval_count,
                    payoff_evaluation_unit="terminal_histories" if self.cfg["exact_payoffs"] else "episodes",
                    total_br_steps=(prev["total_br_steps"] if prev else 0) + sum(e["steps"] for e in events),
                    oracle_events=events, frontiers=[
                        _frontier_link(sol, self.T[t // len(grid)].policy_id, grid[t % len(grid)], v_eff)
                        for t, sol in enumerate(solutions)])
        json_file(self.run / "checkpoints" / _version_path(version, "json"), snap)
        self.snap = snap
        _refresh(self.run)

    def start(self, targets):
        self.T = list(targets)
        self.P = [uniform_policy(self.game, f"warm.s{self.seed}.a0")]
        self.Q = [uniform_policy(self.game, f"warm.s{self.seed}.b0")]
        self.scheduler = TaskScheduler(len(self.T), len(self.cfg["risk_grid"]),
                                      stream(self.seed, "scheduler"), **self.cfg.get("scheduler", {}))
        self.refresh_tables()

    def train(self, method, stage, block, opponents, probabilities, player, own=None, steps=None):
        policy_id = f"{method}.s{self.seed}.{stage}.{block}"
        train_seed = stream(self.seed, "population", stage, block, player)
        steps = self.cfg["br_steps"] if steps is None else steps
        policy, stats = train_br(self.game, opponents, probabilities, player, steps,
                                 train_seed, self.cfg, policy_id, own_population=own)
        event = dict(stage=stage, block=block, player=player, policy_id=policy_id, seed=train_seed,
                     matrix_version=self.snap["version"], steps=steps,
                     stats=stats, opponents=[p.policy_id for p in opponents],
                     w=np.asarray(probabilities).tolist(), task_id=None, floor=None, x=None, mu=None,
                     eta=None, delta=None, C=None, gains=None)
        return policy, event

    def warm(self, targets, reference):
        if not self.snap:
            self.start(targets)
            self.checkpoint("init", -1, reference, "warm-cache", [])
        for k in range(self.snap["version"], self.cfg["warmstart_br_rounds"]):
            self.add_nash_pair("warm", "warm", k, reference, "warm-cache")

    def add_nash_pair(self, method, stage, block, reference, source, budgets=(None, None)):
        # Train both responses against the same frozen empirical game.
        x, y, _ = nash(self.tables["M"])
        a, ea = self.train(method, stage + "_a", block, self.Q, y, 0, steps=budgets[0])
        b, eb = self.train(method, stage + "_b", block, self.P, x, 1, steps=budgets[1])
        self.P.append(a)
        self.Q.append(b)
        self.refresh_tables()
        self.checkpoint(stage, block, reference, source, [ea, eb])

    def expand_a(self, method, stage, block):
        x, y, v = nash(self.tables["M"])
        grid = self.cfg["risk_grid"]
        reference = self.snap["v_ref"]
        v_eff = min(reference, v)
        before = _frontiers(self.tables["M"], self.tables["R"], v_eff, grid)
        opponents, weights = self.Q, y
        if method == "uniform":
            weights = np.full(len(self.Q), 1. / len(self.Q))
        task = None
        if stage == "adaptive_a" and method in ("dace", "random_task", "target_only"):
            task = self.scheduler.select(uniform=method == "random_task")
            k, budget = divmod(task, len(grid))
            target, sol = self.T[k], before[task]
            if method == "target_only":
                opponents, weights = [target], np.ones(1)
            else:
                opponents, weights = _oracle_mixture(target, self.Q, sol.mu, self.registry)
        a, event = self.train(method, stage, block, opponents, weights, 0,
                              own=self.P if method == "psd" else None)
        self.P.append(a)
        self.refresh_tables()
        M, R = self.tables["M"], self.tables["R"]
        # Hold all constraints, targets, and their weights fixed across the added row.
        after = _frontiers(M, R, v_eff, grid)
        gains = np.asarray([new.value - old.value for new, old in zip(after, before)])
        if gains.min() < -1e-6:
            raise ArithmeticError("a fixed-floor frontier fell after adding a feasible choice")
        event.update(C=float(gains.mean()), gains=gains.tolist(), gain_v_eff=v_eff,
                     gain_order="target_major_budget_minor", pre_nash=x.tolist())
        if task is not None:
            delta = R[-1, k] + M[-1] @ sol.mu - sol.eta
            normalized_delta = float(delta / (1. + sol.mu.sum()))
            self.scheduler.update(task, normalized_delta, gains[task])
            event.update(task_id=task, target_id=target.policy_id, epsilon=grid[budget],
                         floor=v_eff-grid[budget], x=sol.x.tolist(), mu=sol.mu.tolist(), eta=sol.eta,
                         Z=float(1. + sol.mu.sum()), delta=float(delta), normalized_delta=normalized_delta,
                         F_before=sol.value, F_after=after[task].value, **sol.diagnostics)
        self.checkpoint(stage, block, reference, self.snap["reference_source"], [event])

    def expand_b(self, method, block):
        x, _, _ = nash(self.tables["M"])
        if method == "uniform":
            x = np.full(len(self.P), 1. / len(self.P))
        b, event = self.train(method, "risk_b", block, self.P, x, 1,
                              own=self.Q if method == "psd" else None)
        self.Q.append(b)
        self.scheduler.new_risk()
        self.refresh_tables()
        self.checkpoint("risk_b", block, self.snap["v_ref"], self.snap["reference_source"], [event])


def _oracle_mixture(target, risks, mu, registry):
    opponents, weights, ids = [], [], {}
    for policy, w in zip([target] + risks, np.r_[1., mu]):
        if w == 0.:
            continue
        digest = registry[policy.policy_id]["sha256"]
        if digest in ids:
            weights[ids[digest]] += w
        else:
            ids[digest] = len(weights)
            opponents.append(policy)
            weights.append(w)
    weights = np.asarray(weights)
    return opponents, weights / weights.sum()


def _exact_reference(game):
    if game.name in ("kuhn_poker", "leduc_poker"):
        return sequence_game_value(game.game) / game.scale, "openspiel_sequence_form_highs"
    return None, "shared_warmstart_security_value"


def _copy_asset(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        # Both manifests point to immutable files, usually on the same filesystem.
        try:
            os.link(src, dest)
        except OSError:
            with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                with src.open("rb") as source:
                    shutil.copyfileobj(source, f)
            os.replace(f.name, dest)


def _import_warm(cache, run, reference, source, grid):
    last = _latest(run)
    cursor = last["version"] if last else -1
    for snap in population_checkpoints(cache):
        if snap["version"] <= cursor:
            continue
        for asset in snap["registry"].values():
            _copy_asset(cache / asset["path"], run / asset["path"])
        rel = snap["matrices"]
        _copy_asset(cache / rel, run / rel)
        v_eff = min(reference, snap["v_ne"])
        if v_eff != snap["v_eff"]:
            with np.load(run / rel, allow_pickle=False) as data:
                solutions = _frontiers(data["M"], data["R"], v_eff, grid)
            snap["frontiers"] = [_frontier_link(s, snap["T"][i // len(grid)], grid[i % len(grid)], v_eff)
                                 for i, s in enumerate(solutions)]
        snap.update(v_ref=reference, reference_source=source, v_eff=v_eff, shortfall=reference-v_eff)
        json_file(run / "checkpoints" / _version_path(snap["version"], "json"), snap)
    _refresh(run)


def _warm_cache(game, cfg, seed, run, targets, signature):
    cache = run.parent.parent / "_warmstart" / str(seed) / signature
    with lock(cache / ".population.lock"):
        pop = _Population(game, cfg, seed, cache)
        ref_file = cache / "reference.json"
        if ref_file.exists():
            ref = _read(ref_file)
            return cache, ref["v_ref"], ref["source"]
        reference, source = _exact_reference(game)
        pop.warm(targets, reference)
        if reference is None:
            reference = pop.snap["v_ne"]
        json_file(ref_file, dict(v_ref=reference, source=source))
    return cache, reference, source


def _selfplay(game, cfg, seed, run, targets, signature):
    pop = _Population(game, cfg, seed, run)
    if pop.snap:
        _refresh(run)
        return
    reference, source = _exact_reference(game)
    if reference is None:
        _, reference, source = _warm_cache(game, cfg, seed, run, targets, signature)
    steps = int((2 * cfg["warmstart_br_rounds"] + 3 * cfg["expansion_blocks"]) * cfg["br_steps"])
    if steps < 1:
        raise ValueError("single-network self-play requires a positive training budget")
    policy_id = f"selfplay.s{seed}"
    train_seed = stream(seed, "selfplay")
    policy, stats = train_selfplay(game, steps, train_seed, cfg, policy_id)
    pop.P, pop.Q, pop.T = [policy], [policy], list(targets)
    pop.scheduler = TaskScheduler(len(targets), len(cfg["risk_grid"]), stream(seed, "scheduler"),
                                  **cfg.get("scheduler", {}))
    pop.refresh_tables()
    event = dict(stage="selfplay", block=-1, policy_id=policy_id, player="both",
                 steps=steps, stats=stats, seed=train_seed, matrix_version=None, task_id=None,
                 floor=None, x=None, mu=None, eta=None, w=None, delta=None, C=None, gains=None)
    pop.checkpoint("selfplay", -1, reference, source, [event])


def _validate(cfg, method, targets):
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    if not targets or len(set(p.policy_id for p in targets)) != len(targets):
        raise ValueError("target policies must be nonempty with distinct ids")
    grid = np.asarray(cfg["risk_grid"], dtype=float)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any(grid < 0):
        raise ValueError("risk_grid must contain finite, nonnegative budgets")
    if min(cfg["expansion_blocks"], cfg["warmstart_br_rounds"]) < 0 or cfg["br_steps"] <= 0:
        raise ValueError("invalid oracle training budget")


def train_population(game, cfg, method, seed, run, targets):
    """Train or resume a run. Each checkpoint commits policies, tables and scheduler state."""
    run = Path(run)
    _validate(cfg, method, targets)
    with lock(run / ".population.lock"):
        # Include the serialized targets to distinguish regenerated banks sharing display ids.
        with TemporaryDirectory(dir=run) as tmp:
            target_assets = {}
            _register(Path(tmp), target_assets, targets)
        settings = {k: v for k, v in cfg.items()
                    if k not in ("method", "methods", "seed", "seeds", "output_root")}
        target_keys = [(p.policy_id, target_assets[p.policy_id]["sha256"]) for p in targets]
        signature = _fingerprint([str(game.game), settings, seed, target_keys])
        identity = dict(signature=signature, method=method, seed=int(seed))
        path = run / "population_identity.json"
        if path.exists() and _read(path) != identity:
            raise ValueError(f"existing population inputs differ at {run}; choose another output directory")
        json_file(path, identity)
        if method == "selfplay":
            _selfplay(game, cfg, seed, run, targets, signature)
        else:
            cursor = _latest(run)
            warm = cfg["warmstart_br_rounds"]
            if cursor is None or cursor["version"] < warm:
                cache, reference, source = _warm_cache(game, cfg, seed, run, targets, signature)
                _import_warm(cache, run, reference, source, cfg["risk_grid"])
            pop = _Population(game, cfg, seed, run)
            completed = pop.snap["version"] - warm
            if method == "nash_standard":
                budgets = standard_psro_budgets(cfg)
                for i in range(completed, len(budgets)):
                    pop.add_nash_pair(method, "standard_nash", i, pop.snap["v_ref"],
                                      pop.snap["reference_source"], budgets[i])
            else:
                for i in range(completed, 3 * cfg["expansion_blocks"]):
                    stage = ("equilibrium_a", "adaptive_a", "risk_b")[i % 3]
                    if stage == "risk_b":
                        pop.expand_b(method, i // 3)
                    else:
                        pop.expand_a(method, stage, i // 3)
            _refresh(run)
    return load_population(run)
