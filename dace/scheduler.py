"""Seeded selection and resumable statistics for target/budget tasks."""
import numpy as np


class TaskScheduler:
    def __init__(self, n_targets, n_budgets, seed, ema=.8, beta=.1, forced_visit_period=5):
        self.n_targets = int(n_targets)
        self.n_budgets = int(n_budgets)
        self.ema, self.beta, self.forced_visit_period = ema, beta, forced_visit_period
        n = self.n_targets * self.n_budgets
        if min(n_targets, n_budgets, forced_visit_period) <= 0 or not 0 <= ema < 1 or beta < 0:
            raise ValueError("invalid task scheduler configuration")
        self.rng = np.random.default_rng(seed)
        self.count = np.zeros(n, dtype=int)
        self.last = np.full(n, -1, dtype=int)
        self.d, self.g = np.zeros(n), np.zeros(n)
        self.t = 0
        targets = self.rng.permutation(n_targets)
        bins = np.array_split(np.arange(n_budgets), min(n_budgets, 4))
        order = self.rng.permutation(len(bins))
        self.initial = [int(targets[i % n_targets] * n_budgets +
                            self.rng.choice(bins[order[i % len(bins)]])) for i in range(4)]

    def select(self, uniform=False):
        if uniform:
            return int(self.rng.integers(self.count.size))
        if self.t < len(self.initial):
            return self.initial[self.t]
        if (self.t + 1) % self.forced_visit_period == 0:
            candidates = np.flatnonzero(self.count == self.count.min())
            oldest = self.last[candidates].min()
            candidates = candidates[self.last[candidates] == oldest]
        else:
            scores = .5 * (self.d + self.g) + self.beta * np.sqrt(np.log1p(self.t) / (1 + self.count))
            candidates = np.flatnonzero(scores == scores.max())
        return int(self.rng.choice(candidates))

    def update(self, task, normalized_delta, task_gain):
        self.d[task] = self.ema * self.d[task] + (1 - self.ema) * max(0., normalized_delta)
        self.g[task] = self.ema * self.g[task] + (1 - self.ema) * max(0., task_gain)
        self.count[task] += 1
        self.last[task] = self.t
        self.t += 1

    def new_risk(self):
        self.d *= .5
        self.g *= .5

    def state(self):
        fields = ("n_targets", "n_budgets", "ema", "beta", "forced_visit_period", "t", "initial")
        state = {key: getattr(self, key) for key in fields}
        state.update({key: getattr(self, key).tolist() for key in ("count", "last", "d", "g")})
        state["rng_state"] = self.rng.bit_generator.state
        return state

    @classmethod
    def from_state(cls, state):
        obj = cls(state["n_targets"], state["n_budgets"], 0,
                  state["ema"], state["beta"], state["forced_visit_period"])
        for key in ("count", "last", "d", "g"):
            setattr(obj, key, np.asarray(state[key]))
        obj.initial, obj.t = state["initial"], state["t"]
        obj.rng.bit_generator.state = state["rng_state"]
        return obj
