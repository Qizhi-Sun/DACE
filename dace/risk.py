"""Sampling and LP separation for a frozen population. No game-tree solver."""
from dataclasses import dataclass

import numpy as np

from dace.engine import play
from dace.experiment import stream
from dace.lp import relative_floor, solve_frontier


class MatchSampler:
    """Fallback for games without the vectorized poker simulator."""

    def __init__(self, game):
        self.game = game

    def draw(self, actors, weights, rival, seed, count):
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(actors), size=count, p=weights)
        seeds = rng.integers(2**63, size=count, dtype=np.uint64)
        return np.array([play(self.game, actors[i], rival, int(s))[1] for i, s in zip(indices, seeds)])


def sampled_column(sampler, actors, rival, seed, count):
    """One independent Monte Carlo estimate per actor, with replayable seeds."""
    seeds = np.array([stream(seed, 'row', i) for i in range(len(actors))], dtype=np.uint32)
    draws = (sampler.draw([a], [1.], rival, int(s), count) for a, s in zip(actors, seeds))
    means, variances = zip(*((v.mean(), v.var(ddof=1)) for v in draws))
    return np.array(means), np.array(variances), seeds


def boundary(M, anchor, sigma, column):
    """Minimize return against the probe under *pre-insertion* constraints."""
    return solve_frontier(M, -np.asarray(column), relative_floor(M, anchor, sigma)).x


def radius(variance, n, error, width=4.):
    """Two-sided empirical Bernstein radius, fixed n. Normalized returns in [-1,1]."""
    if n < 2 or not 0 < error < 1:
        raise ValueError("Need at least two observations and error in (0,1)")
    log = np.log(4 / error)
    return np.sqrt(2 * variance * log / n) + 7 * width * log / (3 * (n - 1))


def confirm(sampler, actors, rival, anchor, mixtures, seed, count, sigma, error):
    """Fresh paired data after selection. Simultaneous intervals for this call."""
    base = sampler.draw(actors, anchor, rival, seed, count)
    results = {}
    for key, x in mixtures.items():
        d = base - sampler.draw(actors, x, rival, seed, count)
        delta = float(d.mean())
        half = float(radius(d.var(ddof=1), count, error / len(mixtures)))
        status = 'violation' if delta - half > sigma else 'below' if delta + half <= sigma else 'unresolved'
        results[key] = dict(mean=delta, lower=delta-half, upper=delta+half, status=status)
    return results


@dataclass
class Probe:
    column: np.ndarray
    variance: np.ndarray
    seeds: np.ndarray
    witness: np.ndarray
    evidence: dict


def probe(sampler, actors, rival, anchor, mix, M, sigma, seed, count, checks, error):
    column, variance, seeds = sampled_column(sampler, actors, rival, stream(seed, 'screen'), count)
    witness = boundary(M, anchor, sigma, column)
    check_seed = stream(seed, 'confirm')
    evidence = confirm(sampler, actors, rival, anchor, dict(task=mix, boundary=witness),
                       check_seed, checks, sigma, error)
    evidence.update(task_estimate=float((anchor-mix) @ column),
                    boundary_estimate=float((anchor-witness) @ column),
                    confirm_seed=check_seed, count=checks, error=error)
    return Probe(column, variance, seeds, witness, evidence)


def sample_losses(sampler, actors, rival, anchor, key, count):
    """One fixed independent audit sample shared by all feasible sets."""
    base = sampler.draw(actors, anchor, rival, key, count)
    stats = []
    for actor in actors:
        d = base - sampler.draw([actor], [1.], rival, key, count)
        stats.append((d.mean(), d.var(ddof=1)))
    return np.asarray(stats).T


def audit_column(name, stats, M, floor, sigma, count, error):
    d, variance = stats
    width = radius(variance, count, error / len(d))
    lo, value, hi = [solve_frontier(M, obj, floor).value for obj in (d-width, d, d+width)]
    return dict(rival=name, lower=lo, estimate=value, upper=hi,
                status='violation' if lo > sigma else 'below' if hi <= sigma else 'unresolved')


def audit_bank(sampler, actors, rivals, M, anchor, sigma, seed, count, error=.05):
    """Cover all mixtures for the given held-out rivals, not all possible opponents."""
    rows = []
    floor = relative_floor(M, anchor, sigma)
    for j, rival in enumerate(rivals):
        key = stream(seed, 'audit', j)
        stats = sample_losses(sampler, actors, rival, anchor, key, count)
        rows.append(audit_column(rival.policy_id, stats, M, floor, sigma, count, error / len(rivals)))
    return rows


def cycle_budget(block, targets, blocks, coverage=True):
    """Reserve one initial challenge per target and share the remaining calls."""
    size = min(targets, blocks - block)
    explore = size // 2 if coverage else 0
    return dict(last=block+size-1, repeat=size-explore, explore=explore, next=None)


def next_challenge(budget, block, k, objectives, probe_result, admitted, seed):
    """Schedule a fresh LP on the updated matrix. Return None to advance the actor."""
    state = dict(budget, next=None)
    end = block == state['last']
    # Keep a single difficult task from exhausting the entire cycle. At
    # the last block, spend the balance on fresh directions and revisits.
    used = budget.get('used', 0) if budget['next'] else 0
    if used >= 2 and not end:
        return state
    e = probe_result.evidence
    if state['repeat'] and admitted and e['task']['status'] == 'violation' and used < 2:
        kind = 'repeat'
        objective = np.asarray(budget['next']['objective']) if budget['next'] else objectives[:, k]
        state['repeat'] -= 1
    elif state['explore'] and (end or e['boundary']['status'] != 'below'):
        state['explore'] -= 1
        if state['explore'] % 2 == 0:
            kind, objective = 'boundary', -probe_result.column
        else:
            # No test histories: include objectives between the training targets.
            weights = np.random.default_rng(seed).dirichlet(np.ones(objectives.shape[1]))
            kind, objective = 'blend', objectives @ weights
    elif end and state['repeat']:
        # Spend any unused repeats revisiting other objectives on the latest bank.
        state['repeat'] -= 1
        k = (k+1) % objectives.shape[1]
        kind, objective = 'revisit', objectives[:, k]
    else:
        return state
    state['used'] = used+1
    state['next'] = dict(kind=kind, k=int(k), objective=objective.tolist())
    return state


def decide(sample, anchor, mix, sigma):
    """Require both independent evidence and a separating matrix column."""
    for key, x in [('task', mix), ('boundary', sample.witness)]:
        if (sample.evidence[key]['status'] == 'violation'
                and (anchor-x) @ sample.column > sigma + 1e-7):
            return key
    return None
