"""LP with a fixed loss bound on original columns and a priced worst added column."""

import numpy as np
from dace.lp import PayoffLP


class RiskLP:
    def __init__(self, loss, bound, extra, beta, cap=None):
        self.n = loss.shape[1]
        self.beta = beta
        self.cap = cap
        self.model = PayoffLP(loss, bound)
        self.loss = loss
        self.bound = bound
        self.extra = extra
        n = self.n
        h = self.model.h
        h.addCol(beta, 0.0, np.inf, 0, [], [])
        if len(extra):
            rows = np.column_stack(
                [extra, -np.ones(len(extra)) if cap is None else np.zeros(len(extra))]
            )
            h.addRows(
                len(rows),
                np.full(len(rows), -np.inf),
                np.full(len(rows), cap or 0.0),
                rows.size,
                np.arange(len(rows)) * (n + 1),
                np.tile(np.arange(n + 1), len(rows)),
                rows.ravel(),
            )

    def solve(self, c):
        m = self.model
        m.h.changeColsCost(self.n, m.ids, -np.asarray(c))
        m.h.run()
        if m.h.getModelStatus() == type(m.optimal).kUnknown:
            # A reused simplex basis can fail numerically across online solves.
            # Discard only solver state and retry the identical LP once.
            print("HiGHS Unknown: retrying without the previous basis", flush=True)
            m.h.clearSolver()
            m.h.run()
        if m.h.getModelStatus() != m.optimal:
            raise RuntimeError(m.h.modelStatusToString(m.h.getModelStatus()))
        sol = m.h.getSolution()
        x = np.asarray(sol.col_value[:-1])
        z = sol.col_value[-1]
        if x.min() < -1e-7 or abs(x.sum() - 1) > 1e-7 or z < -1e-7:
            raise ArithmeticError("Invalid mixture")
        x = np.maximum(x, 0)
        x /= x.sum()
        if (self.loss @ x).max() > self.bound + 1e-7:
            raise ArithmeticError("Original risk exceeded")
        if (
            len(self.extra)
            and (self.extra @ x).max() > (z if self.cap is None else self.cap) + 1e-7
        ):
            raise ArithmeticError("Additional constraint exceeded")
        self.mu = np.maximum(0.0, -np.asarray(sol.row_dual[: len(self.loss)]))
        self.nu = np.maximum(0.0, -np.asarray(sol.row_dual[len(self.loss) + 1 :]))
        if self.cap is None and self.nu.sum() > self.beta + 1e-6:
            raise ArithmeticError("Dual budget exceeded")
        self.value = float(x @ c - self.beta * z)
        return x

    def batch(self, rewards):
        xs = []
        mus = []
        nus = []
        values = []
        for c in rewards.T:
            xs.append(self.solve(c))
            mus.append(self.mu)
            nus.append(self.nu)
            values.append(self.value)
        return tuple(map(np.stack, (xs, mus, nus, values)))


def refine(S, samples, spec, *, mode="board", cap=None, reference=None, rounds=None):
    """All targets share the same cuts. No exact payoff or audit is consulted."""
    own, rival = samples.sides
    Z = own.plans(S.P)
    Q = rival.plans(S.Q)
    pm, base = (S.p @ S.M, S.p @ Z) if reference is None else reference
    loss = (pm - S.M).T
    search = samples.search.T @ np.vstack([Z, base]).T
    evaluate = samples.estimate.T @ np.vstack([Z, base]).T
    plans = []
    extra = np.empty((0, len(S.P)))
    n = spec["rounds"] if rounds is None else rounds
    for i in range(n + 1):
        model = RiskLP(loss, spec["risk"], extra, spec["beta"], cap)
        result = model.batch(S.R)
        if i == n:
            return model, result, plans
        X = result[0]
        challengers = rival.combine(Q, search[:, -1] - X @ search[:, :-1].T, mode)
        reward = challengers @ evaluate
        extra = np.vstack([extra, reward[:, [-1]] - reward[:, :-1]])
        plans.extend(challengers)
