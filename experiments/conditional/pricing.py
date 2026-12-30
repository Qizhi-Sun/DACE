"""Population LP sensitivities for a provisional row. No evaluation oracle."""

import numpy as np

from dace.experiment import stream
from experiments.joint import normalize

# All arms below share an identical first-half sampler given the same state.
RULES = ("priced", "scrambled", "diffuse", "unpriced", "blind", "local", "flat")


def contexts(n):
    """One prior, n ambiguous observations, n known targets. Equal group weights."""
    eye = np.eye(n)
    base = np.full(n, 1 / n)
    return np.vstack((base, (base + eye) / 2, eye)), np.r_[
        1 / 3, np.full(2 * n, 1 / (3 * n))
    ]


def focal(n, k, sweep):
    # Each target has one block of each type over three shuffled sweeps.
    level = (k + sweep) % 3
    return 0 if level == 0 else (level - 1) * n + 1 + k


def broad(q, n_long, n_temp):
    return np.r_[
        0.5 * q, np.full(n_long, 0.25 / n_long), np.full(n_temp, 0.25 / n_temp)
    ]


def distribute(rule, q, mu, nu, key):
    if rule in ("unpriced", "blind"):
        return broad(q, len(mu), len(nu))
    if rule == "scrambled":
        rng = np.random.default_rng(stream(key, "permute"))
        mu, nu = rng.permutation(mu), rng.permutation(nu)
    elif rule == "diffuse":
        mu, nu = np.full_like(mu, mu.mean()), np.full_like(nu, nu.mean())
    elif rule not in ("priced", "local", "flat"):
        raise ValueError(rule)
    return normalize(np.r_[q, mu, nu])


def price(rule, key, ix, old, extended, R, new_R):
    """Use post-insertion optimal masses to weight marginal payoff directions.

    Return the aggregate coefficient of each opponent. A zero-mass row has
    no local signal. Fall back to a direction from the pre-insertion focal LP.
    """
    Q, prior = contexts(R.shape[1])
    X, mu, nu, after = extended.batch(new_R @ Q.T)
    _, old_mu, old_nu, before = old.batch(R @ Q.T)
    mass = X[:, -1]
    total = float(prior @ mass)
    fallback = total <= 1e-8
    if rule == "local" or fallback:
        rho = np.eye(len(Q))[ix]
        mu, nu = old_mu, old_nu
    elif rule == "flat":
        rho = prior
    else:
        rho = prior * mass / total
    q = rho @ Q
    m, v = rho @ mu, rho @ nu
    if rule == "blind":
        q = Q[ix]
    weights = distribute(rule, q, m, v, key)
    return weights, dict(
        rule=rule,
        focal=ix,
        prior=Q[ix].tolist(),
        target_direction=q.tolist(),
        mass=mass.tolist(),
        rho=rho.tolist(),
        total_mass=total,
        fallback=bool(fallback),
        pilot_gain=float(prior @ (after - before)),
        original_mu=m.tolist(),
        original_nu=v.tolist(),
        weights=weights.tolist(),
    )
