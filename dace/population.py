"""Frozen policy populations, incremental payoff tables and stage-level restart."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dace.engine import payoff, uniform_policy
from dace.experiment import METHODS, json_file, lock, standard_psro_budgets, stream
from dace import checkpoints as store
from dace import risk
from dace.lp import nash, padded_anchor, relative_floor, sequence_game_value, solve_frontier
from dace.ppo import train_br, train_relative_rival, train_selfplay
from dace.scheduler import TaskScheduler


def _frontiers(M, R, anchor, grid):
    baseline = relative_floor(M, anchor, 0.)
    return [solve_frontier(M, c, baseline - eps) for c in R.T for eps in grid]


def _frontier_link(sol, target, eps, baseline):
    return dict(target=target, epsilon=float(eps), floor=(baseline - eps).tolist(),
                value=sol.value, **sol.diagnostics)


def _update_tables(game, cfg, seed, P, Q, T, previous, registry, sampler=None):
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
                    count = cfg["payoff_eval_episodes"]
                    if sampler is None:
                        mean, var, count = payoff(game, a, b, eval_seed, count, exact=cfg["exact_payoffs"])
                    else:
                        draws = sampler.draw([a], [1.], b, eval_seed, count)
                        mean, var = draws.mean(), draws.var(ddof=1) if count > 1 else 0.
                    cache[key] = (mean, var, count, eval_seed)
                    eval_count += int(count)
                for arr, value in zip(arrays, cache[key]):
                    arr[i, j] = value
        tables.update({tag + suffix: arr for suffix, arr in zip(("", "_var", "_count", "_seed"), arrays)})
    return tables, eval_count


class _Population:
    def __init__(self, game, cfg, seed, run, *, rollout_factory=None):
        self.rollout_factory = rollout_factory
        self.game, self.cfg, self.seed, self.run = game, cfg, seed, run
        snap = self.snap = store.latest(run)
        self.registry = {} if not snap else snap["registry"].copy()
        self.tables = None
        self.sampler = None
        if not cfg["exact_payoffs"] and game.name in ("kuhn_poker", "leduc_poker"):
            from dace.poker import PokerSampler
            self.sampler = PokerSampler(game)
        if snap:
            self.P, self.Q, self.T = store.groups(run, snap)
            self.scheduler = TaskScheduler.from_state(snap["scheduler"])
            with np.load(run / snap["matrices"], allow_pickle=False) as data:
                self.tables = dict(data)
        else:
            self.P, self.Q, self.T = [], [], []
            self.scheduler = None

    def refresh_tables(self):
        store.register(self.run, self.registry, self.P + self.Q + self.T)
        self.tables, self.eval_count = _update_tables(
            self.game, self.cfg, self.seed, self.P, self.Q, self.T, self.tables, self.registry, self.sampler)

    def checkpoint(self, stage, block, reference, source, events, *, search=None):
        M, R = self.tables["M"], self.tables["R"]
        x, y, v = nash(M)
        if reference is None:  # internal warm cache before the common reference is known
            reference = v
        prev = self.snap
        # Warm checkpoints have provisional anchors. The last warm x is immutable thereafter.
        anchor = x.tolist() if stage in ("init", "warm", "selfplay") else prev["anchor"]
        baseline = relative_floor(M, anchor, 0.)
        grid = self.cfg["risk_grid"]
        solutions = _frontiers(M, R, anchor, grid)
        version = prev["version"] + 1 if prev else 0
        rel = "matrices/" + store.version_path(version, "npz")
        store.save_matrices(self.run / rel, self.tables)
        snap = dict(version=version, stage=stage, block=block,
                    n=len(self.P), m=len(self.Q), matrices=rel,
                    P=[p.policy_id for p in self.P], Q=[p.policy_id for p in self.Q],
                    T=[p.policy_id for p in self.T], registry=self.registry,
                    v_ref=reference, anchor=anchor, baseline=baseline.tolist(),
                    reference_source=source, v_ne=v, x_ne=x.tolist(), y_ne=y.tolist(),
                    scheduler=self.scheduler.state(),
                    payoff_evaluation_count=self.eval_count,
                    payoff_evaluation_unit="terminal_histories" if self.cfg["exact_payoffs"] else "episodes",
                    total_br_steps=(prev["total_br_steps"] if prev else 0) + sum(e["steps"] for e in events),
                    oracle_events=events, frontiers=[
                        _frontier_link(sol, self.T[t // len(grid)].policy_id, grid[t % len(grid)], baseline)
                        for t, sol in enumerate(solutions)])
        if search is not None:
            snap['search'] = search
        elif prev and 'search' in prev:
            snap['search'] = prev['search']
        json_file(self.run / "checkpoints" / store.version_path(version, "json"), snap)
        self.snap = snap
        # JSON checkpoints are the source of truth. Publish cumulative tables once per block.
        if stage in ("risk_b", "selfplay", "standard_nash") and search is None:
            store.publish(self.run)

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
        options = {} if self.rollout_factory is None else {"rollout_factory": self.rollout_factory}
        policy, stats = train_br(self.game, opponents, probabilities, player, steps,
                                 train_seed, self.cfg, policy_id, own_population=own, **options)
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
        x, y = map(np.asarray, (self.snap["x_ne"], self.snap["y_ne"]))
        grid = self.cfg["risk_grid"]
        reference = self.snap["v_ref"]
        anchor = self.snap["anchor"]
        before = _frontiers(self.tables["M"], self.tables["R"], anchor, grid)
        opponents, weights = self.Q, y
        if method == "uniform":
            weights = np.full(len(self.Q), 1. / len(self.Q))
        task = None
        if stage == "adaptive_a" and method in ("dace", "random_task", "target_only"):
            if self.cfg.get("cycle_targets") and method != "random_task":
                cycle, pos = divmod(block, len(self.T))
                rng = np.random.default_rng(stream(self.seed, "cycle", cycle))
                task = int(rng.permutation(len(self.T))[pos])
            else:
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
        after = _frontiers(M, R, anchor, grid)
        gains = np.asarray([new.value - old.value for new, old in zip(after, before)])
        if gains.min() < -1e-6:
            raise ArithmeticError("a fixed-floor frontier fell after adding a feasible choice")
        event.update(C=float(gains.mean()), gains=gains.tolist(), anchor=anchor,
                     gain_order="target_major_budget_minor", pre_nash=x.tolist())
        if task is not None:
            delta = R[-1, k] + M[-1] @ sol.mu - sol.eta
            normalized_delta = float(delta / (1. + sol.mu.sum()))
            self.scheduler.update(task, normalized_delta, gains[task])
            event.update(task_id=task, target_id=target.policy_id, epsilon=grid[budget],
                         floor=relative_floor(M, anchor, grid[budget]).tolist(),
                         risks=self.snap["Q"], x=sol.x.tolist(), mu=sol.mu.tolist(), eta=sol.eta,
                         Z=float(1. + sol.mu.sum()), delta=float(delta), normalized_delta=normalized_delta,
                         F_before=sol.value, F_after=after[task].value, **sol.diagnostics)
        self.checkpoint(stage, block, reference, self.snap["reference_source"], [event])

    def challenge(self, method, stage, block):
        """First challenge the new actor, then the re-solved mixture on the enlarged bank."""
        prior, = self.snap["oracle_events"]
        k = self.snap["T"].index(prior["target_id"])
        sigma = prior["epsilon"]
        M = self.tables["M"]
        anchor = padded_anchor(self.snap["anchor"], len(self.P))
        if stage == "risk_actor":
            mix = np.zeros(len(self.P))
            mix[-1] = 1.
        else:
            mix = solve_frontier(M, self.tables["R"][:, k], relative_floor(M, anchor, sigma)).x
        name = f"{method}.s{self.seed}.{stage}.{block}"
        seed = stream(self.seed, "population", stage, block, 1)
        steps = self.cfg["br_steps"]
        rival, stats = train_relative_rival(self.game, self.P, anchor, mix, steps, seed, self.cfg, name)
        event = dict(stage=stage, block=block, player=1, policy_id=name, seed=seed, steps=steps,
                     stats=stats, matrix_version=self.snap["version"], target_id=prior["target_id"],
                     epsilon=sigma, anchor=anchor.tolist(), challenged=mix.tolist(),
                     opponents=self.snap["P"] * 2, w=(np.r_[anchor, mix] * .5).tolist())
        self.add_rival(rival, event, stage, block)

    def expand_b(self, method, block):
        x, _, _ = nash(self.tables["M"])
        if method == "uniform":
            x = np.full(len(self.P), 1. / len(self.P))
        b, event = self.train(method, "risk_b", block, self.P, x, 1,
                              own=self.Q if method == "psd" else None)
        self.add_rival(b, event, "risk_b", block)

    def search(self, method):
        """One restartable response. Rejected probes also consume their budget."""
        s, cfg = self.snap, self.cfg
        block, version = s['block'], s['version']
        options = cfg['risk_search']
        state = s.get('search')
        if state is None or state['last'] < block:
            state = risk.cycle_budget(block, len(self.T), cfg['expansion_blocks'])
        M, R = self.tables['M'], self.tables['R']
        sigma, = cfg['risk_grid']
        p = padded_anchor(s['anchor'], len(self.P))
        if state['next'] is None:
            k = s['oracle_events'][0]['task_id']
            kind, objective = 'initial', R[:, k]
        else:
            task = state['next']
            k, kind, objective = task['k'], task['kind'], task['objective']
        mix = solve_frontier(M, objective, relative_floor(M, p, sigma)).x
        seed = stream(self.seed, 'risk-search', version)
        name = f'{method}.s{self.seed}.probe.{version}'
        steps = cfg['br_steps']
        rival, stats = train_relative_rival(self.game, self.P, p, mix, steps, seed, cfg, name)
        count, checks = cfg['payoff_eval_episodes'], options['checks']
        sampler = self.sampler or risk.MatchSampler(self.game)
        result = risk.probe(sampler, self.P, rival, p, mix, M, sigma, seed, count, checks, options['error'])
        admitted = risk.decide(result, p, mix, sigma)
        self.eval_count = len(self.P)*count + 3*checks
        if admitted:
            self.Q.append(rival)
            self.scheduler.new_risk()
            store.register(self.run, self.registry, [rival])
            store.append_column(self.tables, self.registry, name, result, count)
        state = risk.next_challenge(state, block, k, R, result, admitted, seed)
        event = dict(stage='risk_b', block=block, player=1, policy_id=name, seed=seed,
                     matrix_version=version, steps=steps, stats=stats, target_id=s['T'][k],
                     kind=kind, objective=np.asarray(objective).tolist(), epsilon=sigma,
                     anchor=p.tolist(), challenged=mix.tolist(), witness=result.witness.tolist(),
                     evidence=result.evidence, admitted=admitted, reward=cfg['relative_reward'],
                     opponents=s['P']*2, w=(np.r_[p, mix]*.5).tolist())
        self.checkpoint('risk_b', block, s['v_ref'], s['reference_source'], [event], search=state)

    def expand_with_search(self, method):
        # Stage and outstanding LP objective are committed together on each call.
        while True:
            snap = self.snap
            if snap['stage'] == 'adaptive_a' or snap.get('search', {}).get('next'):
                self.search(method)
                continue
            block = 0 if snap['stage'] in ('warm', 'init') else snap['block'] + 1
            if block >= self.cfg['expansion_blocks']:
                return
            self.expand_a(method, 'adaptive_a', block)

    def add_rival(self, b, event, stage, block):
        self.Q.append(b)
        self.scheduler.new_risk()
        self.refresh_tables()
        self.checkpoint(stage, block, self.snap["v_ref"], self.snap["reference_source"], [event])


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


def _warm_cache(game, cfg, seed, run, targets, signature):
    cache = run.parent.parent / "_warmstart" / str(seed) / signature
    with lock(cache / ".population.lock"):
        pop = _Population(game, cfg, seed, cache)
        ref_file = cache / "reference.json"
        if ref_file.exists():
            ref = store.read(ref_file)
            return cache, ref["v_ref"], ref["source"]
        reference, source = (_exact_reference(game) if cfg["exact_payoffs"]
                             else (None, "shared_warmstart_security_value"))
        pop.warm(targets, reference)
        if reference is None:
            reference = pop.snap["v_ne"]
        json_file(ref_file, dict(v_ref=reference, source=source))
    return cache, reference, source


def _selfplay(game, cfg, seed, run, targets, signature):
    pop = _Population(game, cfg, seed, run)
    if pop.snap:
        store.publish(run)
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
    if cfg.get("cycle_targets") and len(grid) != 1:
        raise ValueError("Cyclic targets require exactly one risk budget")
    if cfg.get('risk_search') is not None:
        opts = cfg['risk_search']
        if (method not in ('dace', 'target_only') or not cfg.get('cycle_targets')
                or cfg['exact_payoffs'] or cfg.get('relative_reward') not in ('conditional','signed')
                or min(cfg['payoff_eval_episodes'], opts['checks']) < 2 or not 0 < opts['error'] < 1):
            raise ValueError('Risk search requires sampled cyclic DACE with a valid confirmation budget')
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
            store.register(Path(tmp), target_assets, targets)
        settings = {k: v for k, v in cfg.items()
                    if k not in ("method", "methods", "seed", "seeds", "output_root")}
        target_keys = [(p.policy_id, target_assets[p.policy_id]["sha256"]) for p in targets]
        signature = store.fingerprint(["column-floor-v1", str(game.game), settings, seed, target_keys])
        identity = dict(signature=signature, method=method, seed=int(seed))
        path = run / "population_identity.json"
        if path.exists() and store.read(path) != identity:
            raise ValueError(f"existing population inputs differ at {run}; choose another output directory")
        json_file(path, identity)
        if method == "selfplay":
            _selfplay(game, cfg, seed, run, targets, signature)
        else:
            cursor = store.latest(run)
            warm = cfg["warmstart_br_rounds"]
            if cursor is None or cursor["version"] < warm:
                cache, reference, source = _warm_cache(game, cfg, seed, run, targets, signature)
                store.import_warm(cache, run, reference, source)
            pop = _Population(game, cfg, seed, run)
            if "anchor" not in pop.snap:
                raise ValueError("Cannot resume a pre-column-floor population")
            completed = pop.snap["version"] - warm
            if cfg.get('risk_search') is not None:
                pop.expand_with_search(method)
            elif method == "nash_standard":
                budgets = standard_psro_budgets(cfg)
                for i in range(completed, len(budgets)):
                    pop.add_nash_pair(method, "standard_nash", i, pop.snap["v_ref"],
                                      pop.snap["reference_source"], budgets[i])
            else:
                paired = cfg.get("relative_search") and method in ("dace", "target_only", "random_task")
                stages = ("adaptive_a", "risk_actor", "risk_b") if paired else ("equilibrium_a", "adaptive_a", "risk_b")
                for i in range(completed, 3 * cfg["expansion_blocks"]):
                    stage = stages[i % 3]
                    if paired and stage.startswith("risk_"):
                        pop.challenge(method, stage, i // 3)
                    elif stage == "risk_b":
                        pop.expand_b(method, i // 3)
                    else:
                        pop.expand_a(method, stage, i // 3)
            store.publish(run)
    return store.load_population(run)
