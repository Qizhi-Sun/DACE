"""MPE2 with simultaneous policies and a single local-information continuation.
Training rewards are zero-sum; native returns are recorded independently.
"""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from dace.engine import masked_softmax
from dace.experiment import stream
from experiments.conditional.solver import RiskLP
from .arena import Arena, dimensions, sample
from .world import DIMENSIONS, World, utility


def direction(delta):
    axis = np.abs(delta).argmax(1)
    return 1 + 2 * axis + (delta[np.arange(len(axis)), axis] > 0)


@dataclass
class Style:
    """Local scripted opponents. No world state or opponent goal as input."""

    name: str
    role: int
    mode: int
    noise: float
    switch: int

    def act(self, x, t, u):
        m = self.mode
        size = 5
        if self.name == "tag":
            delta = x[:, 8:10]
            if self.role == 0:
                v = x[:, 10:12]
                target = [
                    delta,
                    delta + 0.25 * v,
                    delta + 0.55 * v,
                    delta * 0.6 - x[:, 2:4] * 0.4,
                ][m]
            else:
                avoid = -delta
                left = avoid[:, ::-1] * np.array([-1, 1])
                target = [avoid, left, -left, left if t < self.switch else -left][m]
                target = np.where(np.abs(x[:, 2:4]) > 0.74, -x[:, 2:4], target)
            move = direction(target - 0.17 * x[:, :2])
        elif self.role == 0:
            marks = x[:, 2:6] if self.name == "push" else x[:, :4]
            a, b = marks[:, :2], marks[:, 2:]
            rival = x[:, 6:8] if self.name == "push" else x[:, 4:6]
            near = np.where(((a * a).sum(1) < (b * b).sum(1))[:, None], a, b)
            inferred = np.where(
                (((a - rival) ** 2).sum(1) < ((b - rival) ** 2).sum(1))[:, None], a, b
            )
            target = [
                rival,
                near,
                inferred,
                (a + b) / 2 if t < self.switch else inferred,
            ][m]
            move = direction(target)
        elif self.name == "push":
            goal = x[:, 2:4]
            other = x[:, 7:9] + x[:, 9:11] - goal
            detour = goal[:, ::-1] * np.array([-1, 1])
            target = [
                goal,
                other if t < self.switch else goal,
                goal + 0.5 * detour,
                goal - 0.5 * x[:, -2:],
            ][m]
            move = direction(target - 0.2 * x[:, :2])
        else:
            size = 25
            pair = []
            for i, y in enumerate(np.split(x, 2, axis=1)):
                goal = y[:, :2]
                fake = y[:, 2:4] + y[:, 4:6] - goal
                target = [
                    goal,
                    fake if i == 1 else goal,
                    fake if t < self.switch else goal,
                    y[:, 2 + 2 * i : 4 + 2 * i] if t < self.switch else goal,
                ][m]
                pair.append(direction(target))
            move = 5 * pair[0] + pair[1]
        return np.where(u < self.noise, (u * size / self.noise).astype(int), move)


@dataclass
class Mixture:
    policies: list
    probabilities: np.ndarray


@dataclass
class Route:
    head: object
    tails: list
    weights: tuple | None = None

    def choose(self, view):
        if self.weights is None:
            return np.zeros(len(view), int)
        mean, scale, W, b, V, c = self.weights
        z = np.maximum(0, ((view - mean) / scale) @ W.T + b)
        return (z @ V.T + c).argmax(1)


def primitive(policy):
    return policy.head if isinstance(policy, Route) else policy


def fit_route(head, tails, views, returns, key):
    # Paired advantage versus continuing with the same head. The private
    # training branch affects the label only and cannot enter the router.
    mean = views.mean(0)
    scale = views.std(0).clip(0.05)
    x = torch.tensor((views - mean) / scale, dtype=torch.float32)
    labels = returns - returns[:, [0]]
    y = torch.tensor(labels / max(labels.std(), 0.002), dtype=torch.float32)
    torch.manual_seed(key)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Linear(48, len(tails))
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(35):
        loss = (model(x) - y).square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return Route(
        head, tails, (mean, scale, *(w.detach().numpy() for w in model.parameters()))
    )


def primitive_probs(pi, x):
    if pi.kind != "mlp":
        return pi.batch_probs(x, np.ones((len(x), pi.n_actions), bool))
    for k in ("0", "2", "4"):
        x = x @ pi.weights[k + ".weight"].T + pi.weights[k + ".bias"]
        if k != "4":
            np.maximum(x, 0, out=x)
    return masked_softmax(x, np.ones_like(x, bool))


class Controller:
    """Draw the policy before the first action. Resolve at most one switch at cycle ten."""

    def __init__(self, pool, choice, rng):
        self.policies = []
        self.selected = np.empty(len(choice), int)
        for j in np.unique(choice):
            pi = pool[j]
            ix = np.flatnonzero(choice == j)
            if isinstance(pi, Mixture):
                self.selected[ix] = len(self.policies) + rng.choice(
                    len(pi.policies), len(ix), p=pi.probabilities
                )
                self.policies.extend(pi.policies)
            else:
                self.selected[ix] = len(self.policies)
                self.policies.append(pi)
        self.active = [
            (primitive(self.policies[j]), np.flatnonzero(self.selected == j))
            for j in np.unique(self.selected)
        ]

    def switch(self, view):
        active = []
        for j in np.unique(self.selected):
            ix = np.flatnonzero(self.selected == j)
            p = self.policies[j]
            if isinstance(p, Route):
                ids = p.choose(view[ix])
                for k in np.unique(ids):
                    active.append((p.tails[k], ix[ids == k]))
            else:
                active.append((p, ix))
        self.active = active

    def act(self, obs, u, t):
        actions = np.empty(len(obs), int)
        for pi, ix in self.active:
            if isinstance(pi, Style):
                actions[ix] = pi.act(obs[ix], t, u[ix])
            else:
                actions[ix] = sample(primitive_probs(pi, obs[ix]), u[ix])
        return actions


class Particles(Arena):
    def __init__(self, name, seat, spec):
        super().__init__(name, seat, spec)
        self.games = [dimensions(name, *DIMENSIONS[name][p]) for p in self.roles]
        self.device = "cpu"

    def style(self, side, i, split, key):
        rng = np.random.default_rng(key)
        rate = {"target": 0.06, "history": 0.13, "test": 0.20}[split] + rng.uniform(
            0, 0.04
        )
        return Style(self.name, self.roles[side], i, rate, int(rng.integers(6, 14)))

    def wave(self, target):
        return (target + 24) // 25

    def anchor(self, S):
        return Mixture(S.P, S.p)

    def freeze(self, pi, side):
        return pi

    def reference(self, refs, player, x, mask):
        return np.stack([primitive_probs(pi, x) for pi in refs], axis=1)

    def play(self, pools, selected, rng, learner=None, history=False, views=None):
        n = len(selected[0])
        w = World(self.name, n, rng)
        controls = [
            None
            if learner is not None and j == learner.player
            else Controller(pools[j], selected[j], rng)
            for j in range(2)
        ]
        raw = np.zeros((n, 2))
        prefix = [[], []]
        ids = np.arange(n)
        movement = np.zeros((n, self.games[0].n_actions))
        for t in range(25):
            local = w.observe()
            actions = [None, None]
            draws = rng.random((2, n))
            for j, player in enumerate(self.roles):
                x = local[player]
                if t in (0, 5, 10):
                    prefix[j].append(x)
                if t == 10:
                    visible = np.column_stack(prefix[j])
                    if views is not None:
                        views.append(visible)
                    if controls[j] is not None:
                        controls[j].switch(visible)
                if controls[j] is None:
                    actions[player] = learner.act(
                        ids, x, np.ones((n, self.games[j].n_actions), bool)
                    )
                else:
                    actions[player] = controls[j].act(x, draws[player], t)
            if history:
                movement[ids, actions[self.seat]] += 1
            raw += w.step(*actions)
        raw /= 25.0
        r = utility(self.name, raw) * (1 - 2 * self.seat)
        event = None
        if history:
            event = np.column_stack(
                [*prefix[0], w.observe()[self.seat], movement / 25.0, r]
            )
        return r, event, raw

    def route(self, side, head, tails, rivals, p, key, diff=None):
        """Roll out each tail from matched initial states and identical opening actions."""
        n = self.spec["gate_samples"]
        z = np.random.default_rng(key).choice(len(rivals), n, p=p)
        labels = []
        before = None
        for tail in tails:
            pools = [[Route(head, [tail])], rivals]
            selected = [np.zeros(n, int), z]
            views = []
            if side:
                pools.reverse()
                selected.reverse()
            r, _, _ = self.play(
                pools,
                selected,
                np.random.default_rng(stream(key, "world")),
                views=views,
            )
            if before is not None and not np.array_equal(views[side], before):
                raise ValueError("Mismatched pre-switch observations")
            before = views[side]
            labels.append(r if diff is None else r * diff[z] / p[z])
        return fit_route(head, tails, before, np.stack(labels, 1), stream(key, "fit"))

    def stitch(self, S, head, rivals, w, key):
        # Query a bounded continuation portfolio; dual weights also determine the
        # training distribution used to score those continuations.
        scores = S.R[:, self.target] * w[0] + S.M @ w[1 : 1 + len(S.Q)]
        order = np.argsort(-scores)
        tails = [head] + [primitive(S.P[k]) for k in order[:4]]
        return self.route(0, head, tails, rivals, w, key)

    def solve(self, S, k, key, whole=False):
        self.target = k
        spec = self.spec
        loss = (S.p @ S.M - S.M).T
        extra = np.empty((0, len(S.P)))
        plans = []
        for r in range(spec["rounds"] + 1):
            lp = RiskLP(loss, spec["risk"], extra, spec["beta"])
            result = lp.batch(S.R)
            if r == spec["rounds"]:
                return lp, result, plans
            X = result[0]
            fresh = []
            for j in range(len(X)) if k is None else [k]:
                d = S.p - X[j]
                order = np.argsort(-(d @ S.M))
                options = [S.Q[i] for i in order[:5]]
                head = options[0]
                pi = (
                    head
                    if whole
                    else self.route(
                        1,
                        head,
                        options,
                        S.P,
                        (S.p + X[j]) * 0.5,
                        stream(key, r, j, "search"),
                        d,
                    )
                )
                fresh.append(pi)
            values = self.matrix(
                S.P, fresh, spec["samples"], stream(key, r, "estimate")
            )
            extra = np.vstack([extra, (S.p @ values - values).T])
            plans.extend(fresh)
