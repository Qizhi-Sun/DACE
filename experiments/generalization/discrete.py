"""Two information-state games. Compile legal transitions, then sample actual hands.
Only frozen_audit() constructs an exact payoff matrix or solves a full best response.
"""

from dataclasses import dataclass
import numpy as np
import pyspiel
from scipy.sparse import csr_matrix
from experiments.benchmark_probe import CASES
from experiments.conditional.solver import refine
from .arena import Arena, sample, dimensions


@dataclass
class PolicyTable:
    probs: np.ndarray


class Side:
    def __init__(self):
        self.key = {}
        self.rows = []
        self.groups = {}
        self.previous = []
        self.seq = [(-1, 0, -1, -1)]

    def add(self, state, player, parent, view):
        info = state.information_state_string(player)
        prefix = -1
        if view is not None:
            if view not in self.groups:
                self.groups[view] = len(self.groups)
                self.previous.append(parent)
            prefix = self.groups[view]
        if info not in self.key:
            row = self.key[info] = len(self.rows)
            self.rows.append(
                (
                    state.information_state_tensor(player),
                    state.legal_actions_mask(player),
                )
            )
            ids = []
            for action in state.legal_actions():
                ids.append(len(self.seq))
                self.seq.append((parent, row, action, prefix))
            self.key[info] = (row, ids, parent, prefix)
        row, ids, old, g = self.key[info]
        if parent != old or g != prefix:
            raise ValueError("Nonlocal switch or forgotten own action")
        return row, ids

    def finish(self, name, n):
        obs, mask = zip(*self.rows)
        self.x = np.asarray(obs, np.float32)
        self.mask = np.asarray(mask, bool)
        self.game = dimensions(name, self.x.shape[1], n)
        self.indices = {x.tobytes(): i for i, x in enumerate(self.x)}
        if len(self.indices) != len(self.x):
            raise ValueError("Nonunique observations")
        self.parent, self.row, self.action, self.group = np.array(self.seq).T
        self.previous = np.asarray(self.previous)
        self.early = self.group < 0
        late = np.flatnonzero(~self.early)
        self.late = late[np.argsort(self.group[late])]
        self.starts = np.r_[0, np.cumsum(np.bincount(self.group[late]))]
        depth = np.zeros(len(self.seq), int)
        for j, b in enumerate(self.parent[1:], 1):
            depth[j] = depth[b] + 1
        self.layers = [np.flatnonzero(depth == k) for k in range(1, depth.max() + 1)]
        del self.key, self.rows, self.seq

    def plans(self, policies):
        p = np.stack([a.probs for a in policies])
        z = np.ones((len(p), len(self.row)))
        for ix in self.layers:
            z[:, ix] = p[:, self.row[ix], self.action[ix]] * z[:, self.parent[ix]]
        return z

    def policy(self, z):
        a = np.zeros(self.mask.shape)
        a[self.row[1:], self.action[1:]] = z[1:]
        sums = a.sum(1, keepdims=True)
        return PolicyTable(
            np.where(
                sums > 1e-14,
                a / sums.clip(1e-14),
                self.mask / self.mask.sum(1, keepdims=True),
            ).astype(np.float32)
        )

    def combine(self, Q, D, mode="board", head=None):
        if mode == "whole":
            return Q[(D @ Q.T).argmax(1)]
        scores = D[:, self.early] @ Q[:, self.early].T
        out = np.zeros_like(D)
        for j, b in enumerate(self.previous):
            ix = self.late[self.starts[j] : self.starts[j + 1]]
            eligible = Q[:, b] > 1e-6
            if not eligible.any():
                eligible = Q[:, b] > 0
            if not eligible.any():
                continue
            tails = Q[np.ix_(eligible, ix)] / Q[eligible, b, None]
            v = D[:, ix] @ tails.T
            out[:, ix] = tails[v.argmax(1)]
            scores += v.max(1)[:, None] * Q[:, b]
        base = Q[scores.argmax(1)] if head is None else np.broadcast_to(head, out.shape)
        out[:, self.early] = base[:, self.early]
        out[:, self.late] *= base[:, self.previous[self.group[self.late]]]
        return out

    def best(self, coeff):
        values = coeff.copy()
        for ix in self.layers[::-1]:
            start = np.r_[0, np.flatnonzero(np.diff(self.row[ix])) + 1]
            best = np.maximum.reduceat(values[:, ix], start, axis=1)
            for j, v in enumerate(values):
                np.add.at(v, self.parent[ix[start]], best[j])
        return values[:, 0]


class Discrete(Arena):
    def __init__(self, name, seat, spec):
        super().__init__(name, seat, spec)
        self.device = "cpu"
        case = next(
            c for c in CASES if c.label == {"dice": "LD-6", "goof": "II-GS-5D"}[name]
        )
        game = pyspiel.load_game_as_turn_based(case.game)
        n = game.num_distinct_actions()
        nodes = []
        self.sides = [Side(), Side()]

        def build(s, moves, path, views, prob):
            index = len(nodes)
            edges = np.zeros(n, np.int32)
            chance = np.zeros(n)
            if s.is_terminal():
                nodes.append((-2, 0, edges, chance, s.returns()[seat], path, prob))
            elif s.is_chance_node():
                nodes.append((-1, 0, edges, chance, 0, path, prob))
                for a, p in s.chance_outcomes():
                    chance[a] = p
                    edges[a] = build(s.child(a), moves, path, views, prob * p)
            else:
                if moves == case.cut:
                    views = [s.information_state_string(p) for p in self.roles]
                player = s.current_player()
                k = player ^ seat
                row, ids = self.sides[k].add(s, player, path[k], views[k])
                nodes.append((k, row, edges, chance, 0, path, prob))
                for a, seq in zip(s.legal_actions(), ids, strict=True):
                    pair = path.copy()
                    pair[k] = seq
                    edges[a] = build(s.child(a), moves + 1, pair, views, prob)
            return index

        build(game.new_initial_state(), 0, [0, 0], [None, None], 1.0)
        (
            self.turn,
            self.info,
            self.edges,
            self.chance,
            self.rewards,
            self.path,
            self.prob,
        ) = map(np.asarray, zip(*nodes))
        nodes.clear()
        for side in self.sides:
            side.finish(name, n)
        self.games = [s.game for s in self.sides]
        self.explore = []
        for side in self.sides:
            q = side.mask.astype(float)
            if name == "dice":
                # Bias sufficiently toward short jumps to cover long bid histories.
                q *= 0.60 ** np.cumsum(q, axis=1)
                q[:, -1] = 0.45 * side.mask[:, -1]
            self.explore.append(q / q.sum(1, keepdims=True))

    def freeze(self, pi, side):
        s = self.sides[side]
        return PolicyTable(pi.batch_probs(s.x, s.mask).astype(np.float32))

    def anchor(self, S):
        s = self.sides[0]
        return s.policy(S.p @ s.plans(S.P))

    def wave(self, target):
        return target if self.name == "dice" else (target + 3) // 4

    def reference(self, refs, player, x, mask):
        rows = self.sides[player].indices
        ix = np.array([rows[v.tobytes()] for v in x])
        return np.stack([p.probs[ix] for p in refs], axis=1)

    def play(self, pools, selected, rng, learner=None, history=False):
        size = len(selected[0])
        nodes = np.zeros(size, int)
        if history:
            x = np.zeros((size, self.games[0].obs_dim), np.float32)
            counts = np.zeros((size, self.games[0].n_actions), np.float32)
        while True:
            t = self.turn[nodes]
            if (t == -2).all():
                break
            for k in (-1, 0, 1):
                ix = np.flatnonzero(t == k)
                if not len(ix):
                    continue
                ids = self.info[nodes[ix]]
                if k == -1:
                    a = sample(self.chance[nodes[ix]], rng.random(len(ix)))
                else:
                    s = self.sides[k]
                    if learner is not None and k == learner.player:
                        a = learner.act(ix, s.x[ids], s.mask[ids])
                    else:
                        who = selected[k][ix]
                        p = np.empty((len(ids), s.game.n_actions), np.float32)
                        for j in np.unique(who):
                            rows = who == j
                            p[rows] = pools[k][j].probs[ids[rows]]
                        a = sample(p, rng.random(len(ix)))
                    if history and k == 0:
                        x[ix] = s.x[ids]
                        counts[ix, a] += 1
                nodes[ix] = self.edges[nodes[ix], a]
        r = self.rewards[nodes]
        features = np.column_stack([x, counts, r]) if history else None
        return r, features, np.stack([r, -r], 1)

    def sample_payoffs(self, rng, n):
        shape = tuple(len(s.row) for s in self.sides)
        values = np.zeros(len(self.turn))
        for start in range(0, n, 65536):
            size = min(65536, n - start)
            nodes = np.zeros(size, int)
            weights = np.full(size, 1.0 / n)
            while True:
                t = self.turn[nodes]
                if (t == -2).all():
                    break
                for k in (-1, 0, 1):
                    ix = np.flatnonzero(t == k)
                    if not len(ix):
                        continue
                    p = (
                        self.chance[nodes[ix]]
                        if k == -1
                        else self.explore[k][self.info[nodes[ix]]]
                    )
                    a = sample(p, rng.random(len(ix)))
                    if k >= 0:
                        weights[ix] /= p[np.arange(len(ix)), a]
                    nodes[ix] = self.edges[nodes[ix], a]
            np.add.at(values, nodes, weights * self.rewards[nodes])
        ix = np.flatnonzero(values)
        return csr_matrix((values[ix], self.path[ix].T), shape=shape)

    def solve(self, S, k, key, whole=False):
        rng = np.random.default_rng(key)
        self.search = self.sample_payoffs(rng, self.spec["hands"])
        self.estimate = self.sample_payoffs(rng, self.spec["hands"])
        model, result, plans = refine(
            S, self, self.spec, mode="whole" if whole else "board"
        )
        return model, result, [self.sides[1].policy(y) for y in plans]

    def stitch(self, S, head, rivals, w, key):
        own, other = self.sides
        base = own.plans([head])[0]
        choices = np.vstack([own.plans(S.P), base])
        coeff = self.search @ (w @ other.plans(rivals))
        return own.policy(own.combine(choices, coeff[None, :], head=base)[0])

    def frozen_audit(self, S, X):
        a, b = self.sides
        leaves = self.turn == -2
        A = csr_matrix(
            ((self.prob * self.rewards)[leaves], self.path[leaves].T),
            shape=(len(a.row), len(b.row)),
        )
        reward = (A.T @ a.plans(S.P).T).T
        base = S.p @ reward
        current = X @ reward
        gain = ((current - base) * b.plans(S.T)).sum(1)
        full = b.best(base - current)
        exploit = b.best(-current) - b.best(-base[None, :])[0]
        if np.any(exploit > full + 1e-6):
            raise ArithmeticError("Inconsistent best response")
        return gain, full, exploit
