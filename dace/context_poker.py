"""Offline terminal-return sampling for frozen poker policy pairs."""
from collections import defaultdict

import numpy as np

from dace.engine import _batch_probs


class PokerRewardLaws:
    """Compute the categorical terminal return law once for each encountered pair."""

    def __init__(self, game):
        self.tree = game.exact_tree
        self.outcomes = np.unique(np.concatenate([level[1] for level in self.tree.levels]))
        self.outcome_ids = [np.searchsorted(self.outcomes, level[1]) for level in self.tree.levels]
        self.tables = [{}, {}]
        self.pairs = {}

    def distribution(self, a, b):
        key = (a, b)
        if key in self.pairs:
            return self.pairs[key]
        tables = []
        for player, policy in enumerate(key):
            cache = self.tables[player]
            if policy not in cache:
                cache[policy] = _batch_probs(policy, *self.tree.inputs[player])
            tables.append(cache[policy])

        mass = np.zeros(len(self.outcomes))
        reach = np.ones(1)
        for level, outcome_ids in zip(self.tree.levels, self.outcome_ids):
            terminals, _, parents, chance, categories = level
            mass += np.bincount(outcome_ids, weights=reach[terminals], minlength=len(mass))
            reach = reach[parents] * chance
            for table, (edges, infos, actions) in zip(tables, categories):
                reach[edges] *= table[infos, actions]
        if mass.min() < 0 or not np.isclose(mass.sum(), 1., atol=1e-9, rtol=1e-7):
            raise ValueError('Invalid frozen poker payoff distribution')
        cdf = np.cumsum(mass)
        cdf /= cdf[-1]
        self.pairs[key] = self.outcomes, cdf
        return self.pairs[key]

    def draw_labels(self, actors, state, seed, repeats):
        opponent_source, reward_source = np.random.SeedSequence(seed).spawn(2)
        opponent_rng = np.random.default_rng(opponent_source)
        reward_rng = np.random.default_rng(reward_source)
        means = np.empty(len(actors))
        for i, actor in enumerate(actors):
            counts = defaultdict(int)
            for clone_seed in opponent_rng.integers(2**63, size=repeats, dtype=np.int64):
                counts[state.fork(clone_seed).policy] += 1
            total = 0.
            for opponent, count in counts.items():
                outcomes, cdf = self.distribution(actor, opponent)
                indices = np.searchsorted(cdf, reward_rng.random(count), side='right')
                total += outcomes[indices].sum()
            means[i] = total / repeats
        return means
