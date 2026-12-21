"""Zero-sum matrix games in player A utility units."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


class PayoffLP:
    """Persistent HiGHS model for max c.x subject to D.x <= sigma and simplex."""

    def __init__(self, D, sigma):
        from scipy.optimize._highspy._core import HighsLp, _Highs, HighsModelStatus
        from scipy.sparse import csc_matrix

        self.optimal = HighsModelStatus.kOptimal
        D = _matrix(D)
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Invalid risk budget")
        self.D, self.sigma = D, sigma
        m, n = D.shape
        h = self.h = _Highs()
        for k, v in [
            ("output_flag", False),
            # Reuse SciPy's process-wide scheduler even if linprog initialized it first.
            ("parallel", "off"),
            ("presolve", "off"),
            ("solver", "simplex"),
            ("primal_feasibility_tolerance", 1e-9),
            ("dual_feasibility_tolerance", 1e-9),
        ]:
            h.setOptionValue(k, v)
        lp = HighsLp()
        lp.num_col_, lp.num_row_ = n, m + 1
        lp.col_cost_ = np.zeros(n)
        lp.col_lower_, lp.col_upper_ = np.zeros(n), np.full(n, np.inf)
        lp.row_lower_, lp.row_upper_ = np.r_[np.full(m, -np.inf), 1.0], np.r_[np.full(m, sigma), 1.0]
        A = csc_matrix(np.vstack((D, np.ones(n))))
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        h.passModel(lp)
        self.ids = np.arange(n, dtype=np.int32)

    def solve(self, c):
        h = self.h
        c = np.asarray(c, dtype=float)
        if c.shape != self.ids.shape or not np.isfinite(c).all():
            raise ValueError("Invalid objective")
        h.changeColsCost(len(c), self.ids, -c)
        h.run()
        if h.getModelStatus() != self.optimal:
            raise RuntimeError(f"LP failed: {h.getModelStatus()}")
        sol = h.getSolution()
        x = np.asarray(sol.col_value)
        if x.min() < -1e-7 or abs(x.sum() - 1) > 1e-7:
            raise ArithmeticError("Invalid simplex")
        x = x.clip(0.0)
        x /= x.sum()
        # Any nonnegative multiplier gives a valid upper bound.
        mu = np.maximum(0.0, -np.asarray(sol.row_dual[:-1]))
        gap = (c - self.D.T @ mu).max() + self.sigma * mu.sum() - c @ x
        if abs(gap) > 1e-6 or (self.D @ x).max() > self.sigma + 1e-7:
            raise ArithmeticError("Invalid LP certificate")
        return x


def solve_batch(D, sigma, objectives):
    solver = PayoffLP(D, sigma)
    return np.stack([solver.solve(c) for c in objectives])


class InfeasibleFrontier(ValueError):
    """No mixture satisfies all requested floors."""


def _matrix(M):
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2 or min(M.shape) == 0 or not np.isfinite(M).all():
        raise ValueError("expected a finite, nonempty payoff matrix")
    return M


def _row_nash(M):
    n, m = M.shape
    out = linprog(np.r_[np.zeros(n), -1.],
                  A_ub=np.column_stack((-M.T, np.ones(m))), b_ub=np.zeros(m),
                  A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.],
                  bounds=[(0., None)] * n + [(None, None)], method="highs")
    if not out.success:
        raise RuntimeError(out.message)
    return _simplex(out.x[:-1])


def _simplex(x):
    if np.min(x) < -1e-7 or abs(x.sum() - 1) > 1e-7:
        raise ArithmeticError("solver returned an invalid simplex solution")
    x = np.maximum(x, 0.)
    return x / x.sum()


def nash(M):
    M = _matrix(M)
    x, y = _row_nash(M), _row_nash(-M.T)
    lower, upper = np.min(x @ M), np.max(M @ y)
    if upper - lower > 1e-6 * max(1., abs(upper), abs(lower)):
        raise ArithmeticError("Nash primal-dual gap exceeds tolerance")
    return x, y, float(lower)


@dataclass
class FrontierSolution:
    x: np.ndarray
    value: float
    mu: np.ndarray
    eta: float
    diagnostics: dict


def padded_anchor(anchor, size):
    """A warm-start mixture never assigns mass to actors discovered later."""
    p = np.asarray(anchor, dtype=float)
    if (p.ndim != 1 or not 0 < len(p) <= size or not np.isfinite(p).all()
            or p.min() < 0 or abs(p.sum() - 1.) > 1e-8):
        raise ValueError("Expected a warm-start probability vector over the first actors")
    return np.pad(p, (0, size - len(p)))


def relative_floor(M, anchor, sigma):
    """Use the same payoff estimates as the LP, including every new risk column."""
    M = _matrix(M)
    if not np.isscalar(sigma) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Expected a finite nonnegative loss budget")
    return padded_anchor(anchor, len(M)) @ M - sigma


def solve_frontier(M, c, floor):
    """Maximize c @ x over the simplex with M.T @ x >= floor, one bound per column."""
    M = _matrix(M)
    c = np.asarray(c, dtype=np.float64)
    n, m = M.shape
    floor = np.asarray(floor, dtype=np.float64)
    if floor.ndim == 0:  # Uniform thresholds are still used in independent benchmarks.
        floor = np.full(m, floor.item())
    if (c.shape != (n,) or not np.isfinite(c).all()
            or floor.shape != (m,) or not np.isfinite(floor).all()):
        raise ValueError("expected a finite objective per row and one finite floor per risk column")
    out = linprog(-c, A_ub=-M.T, b_ub=-floor, A_eq=[np.ones(n)],
                  b_eq=[1.], bounds=(0., None), method="highs")
    if out.status == 2:
        raise InfeasibleFrontier(out.message)
    if not out.success:
        raise RuntimeError(out.message)
    x = _simplex(out.x)
    mu = -out.ineqlin.marginals
    if mu.min() < -1e-7:
        raise ArithmeticError("solver returned a negative dual multiplier")
    mu = np.maximum(0., mu)
    eta = float(np.max(c + M @ mu))
    value = float(c @ x)
    dual_value = eta - float(floor @ mu)
    min_slack = float(np.min(x @ M - floor))
    gap = float(dual_value - value)
    if min_slack < -1.01e-7 or abs(gap) > 1e-6 * max(1., abs(dual_value), abs(value)):
        raise ArithmeticError(f"frontier residual exceeds tolerance: gap={gap}, slack={min_slack}")
    diagnostics = dict(solver_status=out.status, solver_message=out.message,
                       min_slack=min_slack, dual_gap=gap, mu_l1=float(mu.sum()))
    return FrontierSolution(x, value, mu, eta, diagnostics)


def frontier(M, c, floor):
    sol = solve_frontier(M, c, floor)
    return sol.x, sol.value, sol.mu, sol.eta


def _sequence_maximin(payoff, own_flow, opponent_flow):
    from scipy.sparse import csr_matrix, hstack

    E, e = own_flow
    F, f = opponent_flow
    # max f @ u s.t. A.T @ realization >= F.T @ u, E @ realization = e.
    n = E.shape[1]
    inequalities = hstack([csr_matrix(-payoff.T), csr_matrix(F.T)], format="csr")
    equalities = hstack([csr_matrix(E), csr_matrix((len(e), len(f)))], format="csr")
    out = linprog(np.r_[np.zeros(n), -f], A_ub=inequalities, b_ub=np.zeros(F.shape[1]),
                  A_eq=equalities, b_eq=e, bounds=[(0., None)] * n + [(None, None)] * len(f),
                  method="highs")
    if not out.success:
        raise RuntimeError(f"sequence-form reference failed: {out.message}")
    return float(-out.fun), np.maximum(0., out.x[:n])


def _sequence_form(game):
    from open_spiel.python.algorithms import sequence_form_utils

    _, sequences, actions, parents, payoffs, _ = sequence_form_utils.construct_vars(game)
    flow = sequence_form_utils.construct_constraint_vars(parents, sequences, actions)
    return sequences, actions, payoffs[0], flow


def sequence_game_value(game):
    """Solve a two-player game's OpenSpiel sequence form in original reward units."""
    _, _, payoff, flow = _sequence_form(game)
    return _sequence_maximin(payoff, flow[0], flow[1])[0]


def sequence_equilibrium(game):
    """Return an OpenSpiel behavior policy for both seats and player 0's game value."""
    from open_spiel.python.algorithms import sequence_form_utils

    sequences, actions, payoff, flow = _sequence_form(game)
    value, a = _sequence_maximin(payoff, flow[0], flow[1])
    negative_value, b = _sequence_maximin(-payoff.T, flow[1], flow[0])
    if abs(value + negative_value) > 1e-7:
        raise ArithmeticError("sequence-form game values disagree between seats")
    policy = sequence_form_utils.sequence_to_policy([a, b], game, sequences, actions)
    return policy, value
