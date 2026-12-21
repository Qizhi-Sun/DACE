"""Poker sampling and independent exact audits of frozen episode-level mixtures."""
from collections import defaultdict
from weakref import WeakKeyDictionary

import numpy as np
import pyspiel
from open_spiel.python import policy
from open_spiel.python.algorithms import policy_aggregator, sequence_form_utils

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
            extra = _batch_probs(policy, obs, mask).cumsum(axis=1)
            cdf = extra if n == 0 else np.concatenate((cdf, extra))
            cache[policy] = cdf
        return cdf

    def draw(self, actors, weights, rival, seed, count):
        """Sample a single hidden actor ID per hand. Same seed pairs two evaluations."""
        rng = np.random.default_rng(seed)
        active = np.flatnonzero(weights)
        actors = [actors[i] for i in active]
        chosen = rng.choice(len(actors), size=count, p=np.asarray(weights)[active])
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
            node[live] = self.step(node[live], action[live])

    def step(self, parent, act):
        """Cache only transitions actually sampled from OpenSpiel."""
        missing = self.edges[parent, act] < 0
        if missing.any():
            for edge in np.unique(parent[missing] * self.width + act[missing]):
                src, a = divmod(int(edge), self.width)
                child = self.add(self.states[src].child(a))
                self.edges[src, a] = child
        return self.edges[parent, act]


class ActorPolicy(policy.Policy):
    def __init__(self, game, actor, role=0):
        super().__init__(game.game, [role])
        self.role = role
        self.game_info = game
        self.actor = actor
        self.cached = {}

    def action_probabilities(self, state, player_id=None):
        key = state.information_state_string(self.role)
        if key not in self.cached:
            probs = self.actor.probs(*self.game_info.inputs(state, self.role))
            self.cached[key] = {action: float(probs[action]) for action in state.legal_actions(self.role)}
        return self.cached[key]


def static_poker(game, P, Q, M):
    """Evaluate the restricted Nash profile in the full game, separately from online play."""
    from open_spiel.python.algorithms import exploitability, expected_game_score

    from dace.engine import payoff
    from dace.lp import nash

    x, y, _ = nash(M)
    players = [[ActorPolicy(game, actor, role) for actor in pool] for role, pool in enumerate((P, Q))]
    joint = policy_aggregator.PolicyAggregator(game.game).aggregate([0, 1], players, [x, y])
    exact = expected_game_score.policy_value(game.game.new_initial_state(), [joint, joint])[0] / game.scale
    mixed = sum(x[i] * y[j] * payoff(game, P[i], Q[j], 0, 1, exact=True)[0]
                for i in np.flatnonzero(x) for j in np.flatnonzero(y))
    if not np.isclose(exact, mixed, atol=1e-6):
        raise ArithmeticError('Aggregated policy differs from episode-level mixture')
    result = exploitability.nash_conv(game.game, joint, return_only_nash_conv=False)
    b_improvement = float(result.player_improvements[1] / game.scale)
    return dict(exact_profile_return=exact, nash_conv=float(result.nash_conv / game.scale),
                worst_response_return=exact - b_improvement, b_deviation_gain=b_improvement)


def audited_worst(game, wrapped, weights):
    active = np.flatnonzero(weights)
    aggregate = policy_aggregator.PolicyAggregator(game.game).aggregate(
        [0], [[wrapped[i] for i in active], []], [weights[active], []])
    table = {key: list(row.items()) for key, row in aggregate.policy[0].items()}
    response = pyspiel.TabularBestResponse(game.game, 1, table)
    return -response.value(game.game.new_initial_state().history_str())/game.scale


def actor_sequences(game, role, actors, ids, actions, parents, flow):
    inputs = {}

    def visit(state):
        if state.is_terminal():
            return
        if state.current_player() == role:
            key = state.information_state_string(role)
            if key not in inputs:
                inputs[key] = game.inputs(state, role)
        for action in state.legal_actions():
            visit(state.child(action))

    visit(game.game.new_initial_state())
    observations, masks = map(np.stack, zip(*inputs.values()))
    probs = np.stack([actor.batch_probs(observations, masks) for actor in actors], axis=-1)
    plans = np.full((len(ids), len(actors)), np.nan)
    plans[0] = 1.
    for key, probabilities in zip(inputs, probs):
        prior = plans[ids[parents[key]]]
        for sequence in actions[key]:
            action = sequence_form_utils.get_action_from_key(sequence)
            plans[ids[sequence]] = prior*probabilities[action]
    A, b = flow
    if not np.allclose(A @ plans, b[:, None], atol=1e-7, rtol=0):
        raise ArithmeticError('Invalid actor realization plans')
    return plans


def sequence_payoffs(game, own, rivals, matrix):
    _, ids, actions, parents, payoffs, _ = sequence_form_utils.construct_vars(game.game)
    flow = sequence_form_utils.construct_constraint_vars(parents, ids, actions)
    P, Q = [actor_sequences(game, i, pool, ids[i], actions[i], parents[i], flow[i])
            for i, pool in enumerate((own, rivals))]
    G = payoffs[0].T @ P / game.scale
    if not np.allclose(G.T @ Q, matrix, atol=1e-7, rtol=0):
        raise ArithmeticError('Sequence-form payoffs disagree with frozen pool')
    return G, flow[1]


class ExactResponse:
    """Batch single-hand best responses to mixtures of frozen player-zero policies."""

    def __init__(self, game, actors):
        from scipy.sparse import csr_matrix
        _, ids, actions, parents, payoffs, _ = sequence_form_utils.construct_vars(game.game)
        flow = sequence_form_utils.construct_constraint_vars(parents, ids, actions)
        own = actor_sequences(game, 0, actors, ids[0], actions[0], parents[0], flow[0])
        self.payoffs = (csr_matrix(payoffs[0]).T @ own) / game.scale
        # Each information set has one previous sequence under perfect recall.
        # Child sequences are valued before their parents, including shared parents.
        links = defaultdict(list)
        for info, children in actions[1].items():
            indices = [ids[1][c] for c in children]
            if indices != [0]:
                links[ids[1][parents[1][info]]].append(indices)
        layers = defaultdict(list)
        pending = [(0, 0)]
        while pending:
            parent, depth = pending.pop()
            for children in links[parent]:
                layers[depth, len(children)].append((parent, children))
                pending.extend((child, depth + 1) for child in children)
        self.groups = []
        for key in sorted(layers, reverse=True):
            parents, children = zip(*layers[key])
            self.groups.append((np.array(parents), np.array(children)))

    def minimum(self, mixtures):
        # This is also linear in the input before minimization, so signed differences
        # give the worst loss to a single common opponent.
        values = self.payoffs @ np.asarray(mixtures).T
        for parents, children in self.groups:
            np.add.at(values, parents, values[children].min(axis=1))
        return values[0]


def audit_mixtures(game, actors, anchor, batches):
    """Read settled hands in bounded batches. Exact values never enter decision making."""
    from dace.lp import padded_anchor
    base = padded_anchor(anchor, len(actors))
    solver = ExactResponse(game, actors)
    w0 = float(solver.minimum(base))
    rows = {}
    for batch in batches:
        frame = batch.to_pandas()
        for (mode, eps, horizon), group in frame.groupby(['mode', 'epsilon', 'horizon']):
            x, counts = np.unique(np.stack(group.mixture), axis=0, return_counts=True)
            risk = w0 - solver.minimum(x)
            loss = -solver.minimum(x - base)
            key = mode, eps, horizon
            row = rows.setdefault(key, dict(mode=mode, epsilon=eps, horizon=horizon, hands=0,
                                  baseline_worst=w0, max_increase=-np.inf, max_loss=-np.inf,
                                  violations=0, loss_violations=0))
            row['hands'] += len(group)
            row['max_increase'] = max(row['max_increase'], risk.max())
            row['max_loss'] = max(row['max_loss'], loss.max())
            row['violations'] += int(counts[risk > eps + 1e-8].sum())
            row['loss_violations'] += int(counts[loss > eps + 1e-8].sum())
    return list(rows.values())
