"""Leduc solvers. Player zero maximizes, utilities are normalized per hand.

RNR: Johanson et al. (2007). OX: Ge et al. (2024), eqs. (1)-(2)
on the disjoint public-card subgames. Solve the constrained problem directly,
without approximating it via the bounded-multiplier gadget.
"""

from collections import defaultdict
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from open_spiel.python.algorithms import sequence_form_utils as sf

from dace.poker import actor_sequences
from dace.lp import nash


def restricted_rnr(M, R, p):
    """Nash response when the hidden fixed-target branch has probability p."""
    if not 0 <= p <= 1:
        raise ValueError("Invalid target probability")
    return np.stack([nash((1 - p) * M + p * r[:, None])[0] for r in R.T])


class LeducForm:
    def __init__(self, game):
        if game.name != "leduc_poker" or game.params:
            raise ValueError("Expected the default two-round Leduc game")
        self.game = game
        _, self.ids, self.acts, self.parents, payoff, _ = sf.construct_vars(game.game)
        self.flow = sf.construct_constraint_vars(self.parents, self.ids, self.acts)
        self.A = sparse.csr_matrix(payoff[0] / game.scale)
        self.n = self.A.shape[0]
        self.E, self.e = self.flow[0]
        F, self.f = self.flow[1]
        self.F = sparse.csr_matrix(F)
        # Columns of F are opponent sequences. Each action at I contributes
        # its terminal payoff plus the sum of its continuation infoset values.
        self.links = []
        roots = defaultdict(list)
        self.parent = {}
        for i, (info, acts) in enumerate(self.acts[1].items()):
            if i == 0:
                assert self.ids[1][acts[0]] == 0
                continue
            prev = self.parents[1][info]
            children = [self.ids[1][a] for a in acts]
            parent = self.ids[1][prev]
            assert F[i, parent] == -1 and np.all(F[i, children] == 1)
            assert parent < min(children)
            self.links.append((i, parent, children))
            if "[Public:" in info and "[Public:" not in prev:
                # At the deal, P1 knows their card, the board and first-round
                # history but not P0's next move. Sum both branches at this root.
                start = info.split("[Private: ")[1].split("]")[0]
                key = (start, info.split("[Public: ")[1].split("[Round2:")[0])
                roots[key].append(i)
                self.parent[key] = parent
        assert len(roots) == 150 and all(len(v) == 2 for v in roots.values())
        H = np.zeros((len(roots), len(F)))
        for j, indices in enumerate(roots.values()):
            H[j, indices] = 1
        self.H = sparse.csr_matrix(H)
        self.pre = [self.parent[k] for k in roots]
        self.early = np.array(["[Public:" not in key for key in self.ids[0]])
        self.eq = sparse.hstack(
            [self.E, sparse.csr_matrix((len(self.e), len(F)))], format="csr"
        )
        self.dual = sparse.hstack([-self.A.T, self.F.T], format="csr")
        self.bounds = [(0, None)] * self.n + [(None, None)] * len(F)

    def plans(self, side, policies):
        return actor_sequences(
            self.game,
            side,
            policies,
            self.ids[side],
            self.acts[side],
            self.parents[side],
            self.flow[side],
        ).T

    def values(self, X):
        """Opponent best response, including signed differences against one rival."""
        z = self.A.T @ np.atleast_2d(X).T
        v = np.zeros((len(self.f), z.shape[1]))
        for i, prev, actions in reversed(self.links):
            v[i] = z[actions].min(axis=0)
            z[prev] += v[i]
        v[0] = z[0]
        return v

    def solve(self, reward, w, inequalities, rhs, bounds):
        obj = np.r_[reward, w]
        sol = linprog(
            -obj,
            A_ub=inequalities,
            b_ub=rhs,
            A_eq=self.eq,
            b_eq=self.e,
            bounds=bounds,
            method="highs",
            options=dict(
                primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9
            ),
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        x = sol.x[: self.n].clip(0)
        if np.max(np.abs(self.E @ x - self.e)) > 1e-7:
            raise ArithmeticError("Invalid realization plan")
        if abs(sol.fun + reward @ x + w @ self.values(x)[:, 0]) > 1e-7:
            raise ArithmeticError("Best response value disagrees with LP")
        return x

    def rnr(self, opponent, p):
        if not 0 <= p <= 1:
            raise ValueError("Invalid target probability")
        return self.solve(
            p * (self.A @ opponent),
            (1 - p) * self.f,
            self.dual,
            np.zeros(self.A.shape[1]),
            self.bounds,
        )

    def ox(self, blueprint, opponents):
        # v stores P0's guaranteed return, hence the opposite sign to the
        # opponent's counterfactual best response value in the paper.
        lower = (self.H @ self.values(blueprint))[:, 0]
        bounds = self.bounds.copy()
        for j in np.flatnonzero(self.early):
            bounds[j] = (blueprint[j], blueprint[j])
        G = sparse.hstack([sparse.csr_matrix((len(lower), self.n)), -self.H])
        inequalities = sparse.vstack([self.dual, G], format="csr")
        rhs = np.r_[np.zeros(self.A.shape[1]), -lower]
        plans = []
        for y in opponents:
            w = self.H.T @ y[self.pre]
            x = self.solve(np.zeros(self.n), w, inequalities, rhs, bounds)
            plans.append(x)
        plans = np.stack(plans)
        if (self.H @ self.values(plans) - lower[:, None]).min() < -1e-7:
            raise ArithmeticError("Unsafe subgame solution")
        return plans
