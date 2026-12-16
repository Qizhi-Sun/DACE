"""Vectorized Monte Carlo hands. Cache only transitions visited by samples."""
from weakref import WeakKeyDictionary

import numpy as np


class PokerSampler:
    def __init__(self, game):
        if game.name not in ('leduc_poker', 'kuhn_poker'):
            raise ValueError("PokerSampler requires sequential poker with explicit chance")
        self.game = game
        self.states = []
        self.infos = [{}, {}]
        self.inputs = [[], []]
        self.tables = [WeakKeyDictionary(), WeakKeyDictionary()]
        self.width = max(game.n_actions, game.game.max_chance_outcomes())
        self.edges = np.full((1024, self.width), -1, dtype=int)
        self.turn = np.empty(1024, dtype=int)
        self.info = np.zeros(1024, dtype=int)
        self.reward = np.zeros(1024)
        self.chance = np.zeros_like(self.edges, dtype=float)
        self.add(game.game.new_initial_state())
        self.episodes = 0

    def add(self, s):
        i = len(self.states)
        if i == len(self.turn):
            for name in ('turn', 'info', 'reward', 'edges', 'chance'):
                arr = getattr(self, name)
                setattr(self, name, np.concatenate([arr, np.full_like(arr, -1 if name == 'edges' else 0)]))
        self.states.append(s)
        if s.is_terminal():
            self.turn[i] = -2
            self.reward[i] = s.returns()[0] / self.game.scale
        elif s.is_chance_node():
            self.turn[i] = -1
            for action, p in s.chance_outcomes():
                self.chance[i, action] = p
            self.chance[i] = self.chance[i].cumsum()
        else:
            p = self.turn[i] = s.current_player()
            key = s.information_state_string(p)
            if key not in self.infos[p]:
                self.infos[p][key] = len(self.inputs[p])
                self.inputs[p].append(self.game.inputs(s, p))
            self.info[i] = self.infos[p][key]
        return i

    def table(self, policy, player):
        cache = self.tables[player]
        cdf = cache.get(policy)
        n = 0 if cdf is None else len(cdf)
        if n < len(self.inputs[player]):
            obs, mask = map(np.stack, zip(*self.inputs[player][n:]))
            extra = policy.batch_probs(obs, mask).cumsum(axis=1)
            cdf = extra if n == 0 else np.concatenate((cdf, extra))
            cache[policy] = cdf
        return cdf

    def draw(self, actors, weights, rival, seed, count):
        """Sample a single hidden actor ID per hand. Same seed pairs two evaluations."""
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(actors), size=count, p=weights)
        node = np.zeros(count, dtype=int)
        self.episodes += count
        while True:
            turn = self.turn[node]
            live = np.flatnonzero(turn != -2)
            if not len(live):
                return self.reward[node]
            u = rng.random(count)
            action = np.zeros(count, dtype=int)
            for p in (-1, 0, 1):
                ix = np.flatnonzero(turn == p)
                if not len(ix):
                    continue
                if p == -1:
                    cdf = self.chance[node[ix]]
                elif p == 1:
                    cdf = self.table(rival, p)[self.info[node[ix]]]
                elif len(actors) == 1:
                    cdf = self.table(actors[0], p)[self.info[node[ix]]]
                else:
                    cdf = np.empty((len(ix), self.game.n_actions))
                    for j, actor in enumerate(actors):
                        rows = np.flatnonzero(chosen[ix] == j)
                        cdf[rows] = self.table(actor, p)[self.info[node[ix[rows]]]]
                action[ix] = (cdf[:, :-1] <= (u[ix] * cdf[:, -1])[:, None]).sum(axis=1)
            parent, act = node[live], action[live]
            missing = self.edges[parent, act] < 0
            if missing.any():
                for edge in np.unique(parent[missing] * self.width + act[missing]):
                    src, a = divmod(int(edge), self.width)
                    child = self.add(self.states[src].child(a))
                    self.edges[src, a] = child
            node[live] = self.edges[parent, act]
