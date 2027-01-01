"""Paired population growth with reusable block checkpoints."""

import os
from pathlib import Path
import numpy as np

from dace.checkpoints import read
from dace.experiment import json_file, stream
from dace.ppo import train_br
from experiments.external import grow
from experiments.fixed_share import target_order
from experiments.joint import Expansion, normalize
from experiments.study.setup import initial
from experiments.study.train import EXT, PAIR
from .sampling import Samples
from .solver import RiskLP, refine
from . import pricing


SWITCH_CONTROLS = ("switch_equal", "switch_shuffle")


def rotated_block(block, blocks):
    """Move each reference budget to another target within its own sweep."""
    start = block // 17 * 17
    size = min(17, blocks - start)
    if size < 2 or block < 0:
        raise ValueError("Need at least two targets to rotate budgets")
    return start + (block - start + size // 2) % size


def switch_weights(mu, nu, within, key, budget=None):
    """A fixed uniform control needs only the two pool sizes, never shadow prices."""
    if within not in ("dual", "equal", "shuffle"):
        raise ValueError(within)
    if budget is None:
        return allocate(mu, nu, within, key)
    budget = np.asarray(budget, dtype=float)
    if (
        budget.shape != (3,)
        or not np.isclose(budget.sum(), 1, rtol=0, atol=1e-10)
        or not (budget >= 0).all()
    ):
        raise ValueError("Expected three nonnegative probabilities summing to one")
    if within == "equal":
        return np.r_[
            budget[0],
            np.full(len(mu), budget[1] / len(mu)),
            np.full(len(nu), budget[2] / len(nu)),
        ]
    if not budget[0]:
        raise ValueError("Positive target probability required")
    return allocate(mu, nu, within, key, budget[1:] / budget[0])


def allocate(mu, nu, mode, key, masses=None):
    """Shuffle and uniform controls keep both risk masses and the target mass."""
    rng = np.random.default_rng(key)

    def redistribute(v, mass):
        # Different populations can have different numbers of active constraints.
        # With no local signal, normalize() supplies a uniform distribution.
        if mass is not None:
            v = normalize(v) * mass
        if mode == "shuffle":
            return rng.permutation(v)
        if mode == "equal":
            return np.full(len(v), v.mean())
        return v

    old, added = masses if masses is not None else (None, None)
    return normalize(np.r_[1.0, redistribute(mu, old), redistribute(nu, added)])


def prior_weights(model, rewards, prior, smooth, budget=None):
    """Price one uncertain target, preserving each risk class's total mass."""
    prior = np.asarray(prior, dtype=float)
    if (
        prior.shape != (rewards.shape[1],)
        or not np.isfinite(prior).all()
        or np.any(prior < 0)
        or not np.isclose(prior.sum(), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Invalid target probabilities")
    if not 0 <= smooth <= 1:
        raise ValueError("Smoothing must be in [0,1]")
    model.solve(rewards @ prior)
    mu, nu = model.mu, model.nu
    dual = switch_weights(mu, nu, "dual", 0, budget)
    uniform = switch_weights(mu, nu, "equal", 0, budget)
    w = (1 - smooth) * dual + smooth * uniform
    return np.r_[prior * w[0], w[1:]]


def schedule(order, history, spec):
    i = len(history)
    if i < spec["final_round"] + spec["coverage_quota"]:
        return order[i]
    # Allocate remaining slots using past all-target marginal improvements.
    # Divide by the number of final-round repeats to prevent monopolization.
    score = []
    for k in range(17):
        gains = [max(0, np.mean(r["delta"])) for r in history if r["k"] == k]
        repeats = sum(r["k"] == k for r in history[spec["final_round"] :])
        score.append((np.mean(gains[-2:]) if gains else 0) / (1 + repeats))
    return int(np.argmax(score)) if max(score) > 0 else order[i]


class Guided(Expansion):
    def __init__(self, sim, cfg, spec, reference=None):
        super().__init__(sim, cfg, spec)
        self.reference = reference

    def training_weights(self, n, mode, k, key, mu, nu):
        if "switch_design" in self.spec:
            rule, within = self.spec["switch_design"][mode]
            block = n - self.spec["warm"] - 1
            origin = None
            if rule in ("copy", "rotate"):
                origin = (
                    block
                    if rule == "copy"
                    else rotated_block(block, self.spec["blocks"])
                )
                ref = read(self.reference / f"{origin:03}_row.json")
                if ref["mode"] != "switch" or ref["block"] != origin:
                    raise ValueError("Wrong reference trajectory")
                if rule == "copy" and (ref["key"], ref["k"]) != (key, k):
                    raise ValueError("Unpaired reference")
                seg = ref["segments"][0]
                a, b = seg["target"], seg["stitched"]
                budget = (a, max(0.0, 1 - a - b), b)
            else:
                budget = None if rule == "own" else self.spec["budgets"][rule]
            weights = switch_weights(mu, nu, within, stream(key, "perm"), budget)
            return weights, dict(
                weights=weights.tolist(),
                original_mu=mu.tolist(),
                original_nu=nu.tolist(),
                reference_block=origin,
                uniform_fallback=within != "equal"
                and budget is not None
                and any(p > 0 and not v.any() for p, v in zip(budget[1:], (mu, nu))),
            )
        masses = None
        audit = {}
        if mode in SWITCH_CONTROLS:
            block = n - self.spec["warm"] - 1
            ref = read(self.reference / f"{block:03}_row.json")
            if (ref["key"], ref["k"], ref["mode"]) != (key, k, "switch"):
                raise ValueError("Unpaired Switch block")
            masses = (ref["dual_original"], ref["dual_added"])
        weights = allocate(
            mu, nu, mode.removeprefix("switch_"), stream(key, "perm"), masses
        )
        if masses is not None:
            ref_segment = ref["segments"][0]
            if not np.allclose(
                [weights[0], weights[1 + len(mu) :].sum()],
                [ref_segment["target"], ref_segment["stitched"]],
                atol=1e-10,
                rtol=0,
            ):
                raise ArithmeticError("Switch group mass mismatch")
            audit = dict(
                weights=weights.tolist(),
                original_mu=mu.tolist(),
                original_nu=nu.tolist(),
                uniform_fallback=mode == "switch_shuffle"
                and any(
                    mass > 1e-10 and not v.any() for v, mass in zip((mu, nu), masses)
                ),
            )
        return weights, audit

    def row(self, S, mode, k, key, name, *, prior=None, smooth=0.0, budget=None):
        batch = Samples(self.sim.game, self.spec["hands"], stream(key, "explore"))
        model, (_, mu, nu, old), plans = refine(S, batch, self.spec)
        priced = mode in self.spec.get("pricing_rules", ())
        if priced:
            targets = S.T
            sweep = (len(S.P) - 1 - self.spec["warm"]) // len(S.T)
            ix = pricing.focal(len(S.T), k, sweep)
            q = pricing.contexts(len(S.T))[0][ix]
            weights = pricing.broad(q, len(S.Q), len(plans))
            audit = {}
        elif prior is None:
            targets = [S.T[k]]
            weights, audit = self.training_weights(len(S.P), mode, k, key, mu[k], nu[k])
            dual_long, dual_extra = mu[k], nu[k]
        else:
            if mode != "switch":
                raise ValueError("Prior experiment requires Switch")
            targets = S.T
            weights = prior_weights(model, S.R, prior, smooth, budget)
            dual_long, dual_extra = model.mu, model.nu
            audit = dict(
                weights=weights.tolist(),
                prior=list(map(float, prior)),
                smooth=smooth,
                budget=budget,
                original_mu=dual_long.tolist(),
                original_nu=dual_extra.tolist(),
            )
        rivals = [*targets, *S.Q] + [
            batch.sides[1].actor(self.sim.game, y, f"{name}-b{j}")
            for j, y in enumerate(plans)
        ]
        records = []

        def learn(probs, steps, seed, state):
            active = np.flatnonzero(probs)
            a, stats = train_br(
                self.sim.game,
                [rivals[j] for j in active],
                probs[active],
                0,
                steps,
                seed,
                self.cfg,
                name,
                rollout_factory=self.factory,
                continuation=state,
            )
            segment = {}
            if "switch_design" in self.spec or priced:
                counts = np.zeros(len(probs), dtype=int)
                counts[active] = stats["opponent_counts"]
                if priced:
                    segment = dict(probs=probs.tolist(), counts=counts.tolist())
                else:
                    audit["opponent_counts"] = counts.tolist()
            records.append(
                dict(
                    steps=stats["actual_steps"],
                    key=seed,
                    target=float(probs[: len(targets)].sum()),
                    stitched=float(probs[len(targets) + len(S.Q) :].sum()),
                    **segment,
                )
            )
            return a

        base_extra = np.stack(plans) @ (
            batch.estimate.T @ (S.p @ batch.sides[0].plans(S.P))
        )

        def extended(row, extra):
            q = len(S.Q)
            loss = np.column_stack([model.loss, S.p @ S.M - row[:q]])
            added = np.column_stack([model.extra, base_extra - extra])
            updated = RiskLP(loss, self.spec["risk"], added, self.spec["beta"])
            return updated, np.vstack([S.R, row[q:]])

        def improvements(row, extra):
            updated, rewards = extended(row, extra)
            return updated.batch(rewards)[3] - old

        def combine(actor, probs):
            own, other = batch.sides
            head = own.plans([actor])[0]
            choices = np.vstack([own.plans(S.P), head])
            enemy = probs @ np.vstack([other.plans([*targets, *S.Q]), np.stack(plans)])
            plan = own.combine(choices, (batch.search @ enemy)[None, :], head=head)[0]
            return own.actor(self.sim.game, plan, name)

        pilot_scores = []
        if priced:
            state = {}
            n = self.steps // 2
            pilot = combine(learn(weights, n, key, state), weights)
            row = self.row_table(S, pilot, stream(key, "probe"), self.samples)
            extra = np.stack(plans) @ (
                batch.estimate.T @ batch.sides[0].plans([pilot])[0]
            )
            temporary, new_R = extended(row, extra)
            weights, audit = pricing.price(mode, key, ix, model, temporary, S.R, new_R)
            dual_long, dual_extra = (
                np.array(audit["original_mu"]),
                np.array(audit["original_nu"]),
            )
            actor = learn(weights, self.steps - n, stream(key, "finish"), state)
        elif (
            mode == "adaptive"
            and len(S.P) >= 1 + self.spec["warm"] + self.spec["final_round"]
        ):
            # Keep one pure specialist and one priced response in contention.
            states = [{}, {}]
            candidates = [np.eye(1, len(weights))[0], weights]
            n = self.steps // 5
            for j, probs in enumerate(candidates):
                a = learn(probs, n, stream(key, "pilot", j), states[j])
                row = self.row_table(S, a, stream(key, "probe"), self.spec["pilot"])
                extra = np.stack(plans) @ (
                    batch.estimate.T @ batch.sides[0].plans([a])[0]
                )
                pilot_scores.append(float(improvements(row, extra).mean()))
            best = int(np.argmax(pilot_scores))
            actor = learn(
                candidates[best],
                self.steps - 2 * n,
                stream(key, "finish"),
                states[best],
            )
        else:
            actor = learn(weights, self.steps, key, None)
        if (
            priced
            or mode == "switch"
            or mode in SWITCH_CONTROLS
            or (mode != "dual" and mode in self.spec.get("switch_design", {}))
        ):
            # Hold Switch's continuation criterion fixed in the PPO ablations.
            routing = np.asarray(records[0]["probs"]) if priced else weights
            actor = combine(actor, routing)

        draws = [
            self.sim.draw([actor], [1.0], b, stream(key, "row", i), self.samples)
            for i, b in enumerate(S.Q + S.T)
        ]
        row = np.array([v.mean() for v in draws])
        extra = np.stack(plans) @ (batch.estimate.T @ batch.sides[0].plans([actor])[0])
        return actor, dict(
            m=row[: len(S.Q)].tolist(),
            r=row[len(S.Q) :].tolist(),
            variance=[float(v.var(ddof=1) / len(v)) for v in draws[: len(S.Q)]],
            segments=records,
            delta=improvements(row, extra).tolist(),
            dual_original=float(dual_long.sum()),
            dual_added=float(dual_extra.sum()),
            pilot_scores=pilot_scores,
            extra_hands=2 * self.spec["hands"]
            + int(priced) * len(draws) * self.samples
            + len(pilot_scores) * len(draws) * self.spec["pilot"],
            **audit,
        )


def train(root, spec, name, seed, trial, *, read=False, initial_state=None):
    source = Path(spec.get("source", root))
    S, t = initial_state or initial(source, seed, spec)
    S = S.clone()
    if os.getenv("DACE_ACCELERATOR"):
        t.cfg["psd_device"] = os.environ["DACE_ACCELERATOR"]
    reference = source / f"s{seed}" / f"t{trial}" / "expansion" / "switch"
    guided = Guided(t.sim, t.cfg, spec, reference)
    path = root / f"s{seed}" / f"t{trial}" / "expansion" / name
    key = stream(seed, "study", trial)
    history = []
    steps = 0
    order = target_order(key, 3)[: spec["blocks"]]
    for i, k in enumerate(order):
        if name in EXT:
            if read and not (path / f"pair_{i:03}.json").exists():
                raise FileNotFoundError(path)
            rec = grow(S, t, path, i, key, t.samples, t.steps, name)
            steps += sum(rec["steps"])
        else:
            if name == "adaptive":
                k = schedule(order, history, spec)
            row, col = PAIR.get(name, (name, "hybrid"))
            for role, mode in (("row", row), ("column", col)):
                if read and not (path / f"{i:03}_{role}.json").exists():
                    raise FileNotFoundError(path)
                trainer = guided if role == "row" and name not in PAIR else t
                rec = trainer.step(S, path, i, k, role, mode, stream(key, role, i))
                if role == "row":
                    history.append(rec)
                steps += sum(s["steps"] for s in rec["segments"])
        if not read:
            print(name, seed, trial, i + 1, steps, len(S.P), len(S.Q), flush=True)
    if steps != spec["blocks"] * 2 * spec["steps"]:
        raise ArithmeticError("Unequal expansion budget")
    if not read:
        json_file(
            path / "summary.json",
            dict(
                steps=steps,
                total=steps + 2 * spec["warm"] * t.steps,
                targets=[r["k"] for r in history],
                rows=len(S.P),
                columns=len(S.Q),
            ),
        )
    return S
