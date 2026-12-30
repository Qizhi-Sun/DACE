"""Evaluate frozen Switch selectors on paired 64-hand matches without refitting."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dace import banks
from dace.context import load_context
from dace.experiment import stream
from dace.lp import nash
from dace.opponents import fixed
from experiments.paired import csv
from experiments.study import setup
from experiments.study.online import match
from .evidence import EvidenceSelector, evidence
from .expand import train
from .prior import PARENTS
from .solver import RiskLP


class Trace:
    """Retain each pre-deal mixture for later scoring, never expose the opponent."""

    def __init__(self, selector, solver):
        self.selector = selector
        self.solver = solver

    def reset(self, count):
        self.rows = []
        if self.selector is not None:
            self.selector.reset(count)

    def select(self, c):
        if self.selector is None:
            X = np.stack([self.solver.solve(row) for row in c])
        else:
            X = self.selector.select(c)
        self.rows.append(X)
        return X

    def observe(self, events, last):
        if self.selector is not None:
            self.selector.observe(events, last)


def score(game, state, frozen, n, horizon):
    """This function only receives completed matches. It cannot influence play."""
    from experiments.robust import LeducForm

    form = LeducForm(game)
    plans = form.plans(0, state.P)
    base = state.p @ plans
    floor = form.values(base)[0, 0]
    rows = []
    for labels, rewards, history, rivals, mix in frozen:
        expected = np.full(len(labels), np.nan)
        risk = np.full((len(labels), 2), np.nan)
        if history:
            assert len(history) == horizon - 1
            Y = form.plans(1, rivals)
            if mix is not None:
                Y = (mix @ Y)[None]
            X = np.stack(history).reshape(horizon - 1, len(labels), n, len(state.P))
            avg = (state.p + (horizon - 1) * X.mean((0, 2))) / horizon
            expected = ((avg @ plans) @ (form.A @ Y.T)).diagonal()
            if labels[0][0] == "target":
                values = []
                X = X.reshape(-1, len(state.P))
                for i in range(0, len(X), 1024):
                    V = X[i : i + 1024] @ plans
                    values.append(
                        np.stack(
                            [floor - form.values(V)[0], -form.values(V - base)[0]], 1
                        )
                    )
                risk = np.concatenate(values).reshape(
                    horizon - 1, len(labels), n, 2
                ).sum((0, 2)) / (n * horizon)
        for j, (family, opponent) in enumerate(labels):
            rows.append(
                dict(
                    family=family,
                    opponent=opponent,
                    observed=rewards[:, j * n : (j + 1) * n].mean(),
                    expected=expected[j],
                    exploit=risk[j, 0],
                    full=risk[j, 1],
                )
            )
    return pd.DataFrame(rows)


def replay(root, seed, trial, arm, mode, device):
    spec = yaml.safe_load((root / "config_resolved.yaml").read_text())
    method = arm if "pricing_rules" in spec else PARENTS[arm]
    if (
        seed not in spec["seeds"]
        or trial not in range(spec["repeats"])
        or method not in spec["arms"]
        or (spec["smoke"] and "pricing_rules" not in spec)
    ):
        raise ValueError("Requires an existing full Switch run")
    folder = root / f"s{seed}" / f"t{trial}"
    warm, t = setup.initial(root, seed, spec)
    S = train(root, spec, method, seed, trial, read=True, initial_state=(warm, t))
    game = t.sim.game
    models = load_context(
        game, S.P, dict(t.cfg, device=device), folder / "online" / method
    )
    with np.load(folder / "solver" / f"{method}.npz") as z:
        solver = RiskLP(z["loss"], spec["risk"], z["extra"], spec["beta"])
    np.testing.assert_allclose(solver.loss, (S.p @ S.M - S.M).T, atol=1e-9)
    selector = None
    if mode != "original":
        _, known = banks.build_bank(game, t.cfg, seed, "train")
        lookup = evidence(
            game, warm, known, spec["hands"], stream(seed, "trace-offline", trial)
        )
        selector = EvidenceSelector(lookup, S.R, solver, mode)
    n, h = spec["eval_matches"], 4 if spec["smoke"] else 64
    frozen = []

    def simulate(labels, rivals, key, templates=None, mix=None, keep=True):
        trace = Trace(selector, solver) if keep else selector
        games = None if templates is None else [g for g in templates for _ in range(n)]
        r, _, _ = match(
            S,
            t,
            models,
            "lp",
            rivals,
            key,
            n * len(labels),
            h,
            templates=games,
            mix=mix,
            solver=solver,
            selector=trace,
        )
        frozen.append((labels, r, trace.rows if keep else None, rivals, mix))

    targets = [fixed(p, p.policy_id, p.policy_id, "target") for p in S.T]
    simulate(
        [("target", str(i)) for i in range(len(targets))],
        S.T,
        stream(seed, "ad-target-online-v1", trial),
        templates=targets,
    )
    for other in spec["seeds"]:
        if other == seed:
            continue
        U, _ = setup.initial(root, other, spec)
        simulate(
            [("cross", str(other))],
            U.Q,
            stream(seed, "cross-warm-v1", trial, other),
            mix=nash(U.M)[1],
        )
    templates, rivals = banks.build_bank(game, t.cfg, seed, "test")
    simulate(
        [(g.family, g.identity) for g in templates],
        rivals,
        stream(seed, "conditional-online", trial),
        templates=templates,
        keep=False,
    )
    return score(game, S, frozen, n, h).assign(
        seed=seed, trial=trial, arm=arm, mode=mode
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source", type=Path, default=Path("outputs_conditional/factorial_long")
    )
    ap.add_argument("--out", type=Path, default=Path("outputs_conditional/replay"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--trial", type=int, required=True)
    ap.add_argument("--arm", choices=PARENTS, required=True)
    ap.add_argument(
        "--mode",
        choices=["original", "menu", "belief", "gate", "guarded", "cautious"],
        required=True,
    )
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    df = replay(args.source, args.seed, args.trial, args.arm, args.mode, args.device)
    csv(args.out / f"{args.mode}_{args.seed}_{args.trial}_{args.arm}.csv", df)


if __name__ == "__main__":
    main()
