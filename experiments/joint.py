"""Sample-only expansion of rows and columns for the three coordinated studies."""

from dataclasses import dataclass
import numpy as np

from dace import checkpoints as store
from dace.experiment import json_file, stream
from dace.lp import PayoffLP, padded_anchor, relative_floor, solve_frontier
from dace.ppo import train_br, train_relative_rival
from experiments.ablation import BUDGET

# Each pair is (row generator, column generator). None freezes that side.
STAGES = {
    "rows": {
        "uniform": ("uniform", None),
        "single": ("single", None),
        "multi_uniform": ("multi_uniform", None),
        "multi": ("multi", None),
        "selection": ("selection", None),
    },
    "columns": {a: (None, a) for a in ("single", "mean", "adaptive", "hybrid")},
    "joint": {
        "A": ("single", "single"),
        "B": ("multi", "single"),
        "C": ("single", "hybrid"),
        "D": ("multi", "hybrid"),
    },
}


def normalize(v):
    v = np.asarray(v, dtype=float)
    if not np.isfinite(v).all() or v.min() < 0:
        raise ValueError("invalid sampling probabilities")
    return v / v.sum() if v.sum() else np.full_like(v, 1 / len(v))


def target_group(mu, k, key=0):
    # Include the scheduled target and two with similar active risk constraints.
    norm = np.linalg.norm(mu, axis=1)
    similarity = (mu @ mu[k]) / np.maximum(norm * norm[k], 1e-15)
    similarity[k] = -np.inf
    # Ties (especially all-zero duals) should not favor the first two targets.
    ids = np.lexsort((np.random.default_rng(key).permutation(len(mu)), -similarity))[:2]
    w = np.zeros(len(mu))
    w[k] = 0.5
    w[ids] = 0.25
    return w


def row_weights(mu, alpha, uniform, duplicate):
    risk = np.ones(mu.shape[1]) if uniform else alpha @ mu
    allowed = np.ones(len(risk), bool)
    if duplicate:
        allowed[0] = False
    weights = np.zeros_like(risk)
    weights[allowed] = normalize(risk[allowed])
    return 0.5 * np.r_[alpha, weights]


def challenge_weights(loss, eps=BUDGET):
    # Emphasize shared excess; retain a worst-target term and exploration.
    excess = np.maximum(loss - eps, 0)
    if not excess.any():
        return normalize(np.exp((loss - loss.max()) / 0.005))
    return (
        0.7 * normalize(excess)
        + 0.2 * np.eye(len(loss))[loss.argmax()]
        + 0.1 / len(loss)
    )


def mixtures(M, R, p, eps=BUDGET):
    solver = PayoffLP((p @ M - M).T, eps)
    return np.stack([solver.solve(c) for c in R.T])


@dataclass
class Pool:
    P: list
    Q: list
    T: list
    M: np.ndarray
    R: np.ndarray
    p: np.ndarray
    variance: np.ndarray

    def clone(self):
        return Pool(
            self.P.copy(), self.Q.copy(), self.T, self.M, self.R, self.p, self.variance
        )

    def apply(self, folder, rec):
        (policy,) = store.load_actors(folder, rec, [rec["name"]])
        if rec["role"] == "row":
            self.P.append(policy)
            self.p = padded_anchor(self.p, len(self.P))
            self.M = np.vstack([self.M, rec["m"]])
            self.variance = np.vstack([self.variance, rec["variance"]])
            self.R = np.vstack([self.R, rec["r"]])
        elif rec["admit"]:
            self.Q.append(policy)
            self.M = np.column_stack([self.M, rec["m"]])
            self.variance = np.column_stack([self.variance, rec["variance"]])


class Expansion:
    def __init__(self, sim, cfg, spec):
        self.sim, self.cfg, self.spec = sim, cfg, spec
        self.steps, self.samples = spec["steps"], spec["samples"]
        self.factory = sim.rollout_factory()

    def row_table(self, S, a, key, n):
        return np.array(
            [
                self.sim.draw([a], [1.0], b, stream(key, i), n).mean()
                for i, b in enumerate(S.Q + S.T)
            ]
        )

    def row(self, S, mode, k, key, name):
        floor = relative_floor(S.M, S.p, BUDGET)
        sols = [solve_frontier(S.M, c, floor) for c in S.R.T]
        mu = np.stack([s.mu for s in sols])
        eta = np.array([s.eta for s in sols])
        old = np.array([s.value for s in sols])
        one = np.eye(len(sols))[k]
        group = target_group(mu, k, stream(key, "tie"))
        rivals = S.T + S.Q
        records = []

        def segment(alpha, steps, seed, state):
            weights = row_weights(
                mu, alpha, mode in ("uniform", "multi_uniform"), alpha[0] > 0
            )
            allowed = np.arange(int(alpha[0] > 0), len(S.Q))
            risk = weights[len(alpha) :]
            raw = (alpha @ mu)[allowed]
            if mode == "loss":
                raw = np.maximum((S.p @ S.M - S.M[S.R[:, k].argmax()])[allowed], 0)
                risk[allowed] = 0.5 * normalize(raw)
            elif mode == "shuffle":
                risk[allowed] = np.random.default_rng(stream(seed, "perm")).permutation(
                    risk[allowed]
                )
            elif mode in ("target_only", "raw"):
                risk[:] = 0
                if mode == "raw":
                    risk[allowed] = raw
                weights = normalize(np.r_[alpha, risk])
            use = np.flatnonzero(weights)
            a, stats = train_br(
                self.sim.game,
                [rivals[i] for i in use],
                weights[use],
                0,
                steps,
                seed,
                self.cfg,
                name,
                rollout_factory=self.factory,
                continuation=state,
            )
            counts = np.zeros(len(rivals), int)
            counts[use] = stats["opponent_counts"]
            records.append(
                dict(
                    alpha=alpha.tolist(),
                    steps=stats["actual_steps"],
                    key=seed,
                    target_fraction=float(counts[: len(S.T)].sum() / counts.sum()),
                    raw_mass=float(raw.sum()),
                    target_probability=float(weights[: len(alpha)].sum()),
                    risk_support=int(np.count_nonzero(weights[len(S.T) :])),
                    risk_weights=weights[len(S.T) :].tolist(),
                )
            )
            return a

        if mode == "selection":
            # Three independently initialized pilots, followed by continuation of the winner.
            short = self.steps * 15 // 100
            states = [{} for _ in range(3)]
            candidates = [one, group]
            scores = []
            for i in range(3):
                a = segment(
                    candidates[i],
                    short,
                    key if i == 0 else stream(key, "pilot", i),
                    states[i],
                )
                row = self.row_table(
                    S, a, stream(key, "pilot-table"), self.spec["pilot"]
                )
                m, r = row[: len(S.Q)], row[len(S.Q) :]
                if i == 0:
                    gaps = np.maximum(r + mu @ m - eta, 0)
                    candidates.append(0.5 * one + 0.5 * normalize(gaps))
                M, R = np.vstack([S.M, m]), np.vstack([S.R, r])
                X = mixtures(M, R, np.r_[S.p, 0.0])
                scores.append(float(((X * R.T).sum(1) - old).mean()))
            winner = int(np.argmax(scores))
            a = segment(
                candidates[winner],
                self.steps - 3 * short,
                stream(key, "finish"),
                states[winner],
            )
        else:
            scores, winner = [], None
            a = segment(
                group if mode.startswith("multi") else one, self.steps, key, None
            )
        draws = [
            self.sim.draw([a], [1.0], b, stream(key, "row", i), self.samples)
            for i, b in enumerate(S.Q + S.T)
        ]
        row = np.array([v.mean() for v in draws])
        var = [float(v.var(ddof=1) / self.samples) for v in draws[: len(S.Q)]]
        M, R = np.vstack([S.M, row[: len(S.Q)]]), np.vstack([S.R, row[len(S.Q) :]])
        new = (mixtures(M, R, np.r_[S.p, 0.0]) * R.T).sum(1)
        return a, dict(
            m=row[: len(S.Q)].tolist(),
            r=row[len(S.Q) :].tolist(),
            segments=records,
            pilot_scores=scores,
            winner=winner,
            delta=(new - old).tolist(),
            variance=var,
            extra_hands=len(scores) * len(rivals) * self.spec["pilot"],
        )

    def response(self, S, x, steps, key, name, state=None):
        keep = np.flatnonzero(S.p + x)
        return train_relative_rival(
            self.sim.game,
            [S.P[i] for i in keep],
            S.p[keep],
            x[keep],
            steps,
            key,
            self.cfg,
            name,
            rollout_factory=self.factory,
            continuation=state,
        )

    def challenge(self, S, mode, k, key, name):
        X = mixtures(S.M, S.R, S.p)
        active = np.flatnonzero(S.p + X.sum(0))
        weights = (
            np.eye(len(X))[k]
            if mode in ("single", "ordinary")
            else np.ones(len(X)) / len(X)
        )
        segments = []
        state = {}
        # Match the segmentation and monitoring data budget across the four arms.
        for i in range(4):
            segkey = stream(key, "round", i)
            if mode == "ordinary":
                mix = weights @ X
                keep = np.flatnonzero(mix)
                b, stats = train_br(
                    self.sim.game,
                    [S.P[j] for j in keep],
                    mix[keep],
                    1,
                    self.steps // 4,
                    segkey,
                    self.cfg,
                    name,
                    rollout_factory=self.factory,
                    continuation=state,
                )
            else:
                b, stats = self.response(
                    S, weights @ X, self.steps // 4, segkey, name, state
                )
            log = dict(alpha=weights.tolist(), steps=stats["actual_steps"], key=segkey)
            segments.append(log)
            if i < 3:
                col = np.array(
                    [
                        self.sim.draw(
                            [S.P[j]],
                            [1.0],
                            b,
                            stream(key, "probe", i, int(j)),
                            self.spec["pilot"],
                        ).mean()
                        for j in active
                    ]
                )
                loss = (S.p - X)[:, active] @ col
                log["loss"] = loss.tolist()
                if mode == "adaptive":
                    weights = challenge_weights(loss)
        draws = [
            self.sim.draw([a], [1.0], b, stream(key, "column", j), self.samples)
            for j, a in enumerate(S.P)
        ]
        col = np.array([v.mean() for v in draws])
        var = [float(v.var(ddof=1) / self.samples) for v in draws]
        losses = (S.p - X) @ col
        excess = np.maximum(losses - BUDGET, 0)
        # Independent confirmation after screening; never access final audit data.
        idx = int(losses.argmax())
        ck = stream(key, "confirm")
        n = self.spec["check"]
        base = self.sim.draw(S.P, S.p, b, ck, n)
        confirm = float((base - self.sim.draw(S.P, X[idx], b, ck, n)).mean())
        admit = bool(excess.max() > 0 and confirm > BUDGET)
        return b, dict(
            m=col.tolist(),
            segments=segments,
            admit=admit,
            loss=losses.tolist(),
            variance=var,
            coverage=float(excess.mean()),
            worst=idx,
            confirm=confirm,
            extra_hands=3 * len(active) * self.spec["pilot"] + 2 * n,
        )

    def step(self, S, folder, block, k, role, mode, key):
        path = folder / f"{block:03}_{role}.json"
        if mode == "hybrid":
            mode = "single" if block % 2 == 0 else "adaptive"
        desc = dict(
            role=role, mode=mode, key=key, k=k, block=block, shape=list(S.M.shape)
        )
        if not path.exists():
            name = f"{folder.name}-{key}-{role}"
            fn = self.row if role == "row" else self.challenge
            policy, data = fn(S, mode, k, key, name)
            registry = {}
            store.register(folder, registry, [policy])
            json_file(path, dict(**desc, name=name, registry=registry, **data))
        rec = store.read(path)
        if (
            any(rec[k] != v for k, v in desc.items())
            or sum(v["steps"] for v in rec["segments"]) != self.steps
        ):
            raise ValueError(f"Block mismatch {path}")
        S.apply(folder, rec)
        return rec
