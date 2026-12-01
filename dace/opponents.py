"""Match-level opponent templates. Policies themselves remain frozen."""
from copy import copy
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Opponent:
    first: object
    second: object
    identity: str
    lineage: str
    family: str
    kind: str

    def start(self, seed):
        return MatchState(self, seed)


def fixed(policy, identity, lineage, family):
    return Opponent(policy, None, identity, lineage, family, 'fixed')


def switching(first, second, identity, lineage, kind):
    if kind not in ('fixed_switch', 'hazard', 'adaptive'):
        raise ValueError(f'Unknown switching rule {kind}')
    return Opponent(first, second, identity, lineage, kind, kind)


class MatchState:
    def __init__(self, opponent, seed):
        self.opponent = opponent
        self.rng = np.random.default_rng(seed)
        self.episodes = 0
        self.second = False
        self.pending_hazard = False

    @property
    def policy(self):
        if self.pending_hazard:
            self.second = self.rng.random() < .1
            self.pending_hazard = False
        return self.opponent.second if self.second else self.opponent.first

    def next_policy_distribution(self):
        """Offline conditional regret only. Does not draw or reveal a future transition."""
        if self.pending_hazard:
            return [(self.opponent.first, .9), (self.opponent.second, .1)]
        return [(self.opponent.second if self.second else self.opponent.first, 1.)]

    def update(self, trajectory, reward):
        self.episodes += 1
        kind = self.opponent.kind
        if kind == 'fixed_switch':
            self.second = self.episodes >= 16
        elif kind == 'adaptive' and reward > 0:
            # Against A, a positive settled A payoff is a loss. B changes actor.
            self.second = not self.second
        elif kind == 'hazard':
            self.pending_hazard = not self.second

    def fork(self, seed):
        # The template and frozen policy parameters are immutable during a match.
        clone = copy(self)
        clone.rng = np.random.default_rng(seed)
        return clone
