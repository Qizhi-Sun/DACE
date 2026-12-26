"""OpenSpiel games, player-local policies, trajectories, and two-player payoff estimates."""

from functools import cached_property
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pyspiel


def categorical(p, rng):
    """Sample validated model probabilities while tolerating float32 roundoff."""
    cdf = np.cumsum(p, dtype=np.float64)
    draw = min(rng.random() * cdf[-1], np.nextafter(cdf[-1], 0.))
    return int(np.searchsorted(cdf, draw, side="right"))


class Game:
    def __init__(self, name, params=None):
        self.requested_name = self.name = name
        self.params = dict(params or {})
        if name == "markov_soccer" and name not in pyspiel.registered_names():
            self.name = "oshi_zumo"
            self.params = dict(coins=5, size=2, min_bid=1, horizon=self.params.get("horizon", 40))
        self.game = pyspiel.load_game(self.name, self.params)
        kind = self.game.get_type()
        if self.game.num_players() != 2 or kind.utility != pyspiel.GameType.Utility.ZERO_SUM:
            raise ValueError("DACE requires a two-player zero-sum game")
        self.use_information_state = kind.provides_information_state_tensor
        self.obs_dim = (self.game.information_state_tensor_size() if self.use_information_state
                        else self.game.observation_tensor_size())
        self.n_actions = self.game.num_distinct_actions()
        self.scale = float(max(abs(self.game.min_utility()), abs(self.game.max_utility())))
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Expected a finite nonzero utility scale")
        self.feature_dim = self.obs_dim + 2 * self.n_actions + 4
        self.reset(0)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.state = self.game.new_initial_state()
        return self.state

    def observe_state(self, state, player):
        tensor = (state.information_state_tensor(player) if self.use_information_state
                  else state.observation_tensor(player))
        return np.asarray(tensor, dtype=np.float32)

    def inputs(self, state, player):
        return self.observe_state(state, player), np.asarray(state.legal_actions_mask(player), dtype=bool)

    def observation(self, player):
        return self.observe_state(self.state, player)

    def legal_mask(self, player):
        return np.asarray(self.state.legal_actions_mask(player), dtype=bool)

    def current_player(self):
        return self.state.current_player()

    def chance_outcomes(self):
        return self.state.chance_outcomes()

    def step(self, action):
        if self.state.is_simultaneous_node():
            self.state.apply_actions(list(action))
        else:
            self.state.apply_action(int(action))

    def is_terminal(self):
        return self.state.is_terminal()

    def returns(self):
        return np.asarray(self.state.returns()) / self.scale

    @cached_property
    def exact_tree(self):
        if self.name not in ("kuhn_poker", "leduc_poker"):
            raise ValueError("Exact enumeration is supported for Kuhn and Leduc")
        return _ExactTree(self)


def sample_chance(state, rng):
    actions, probs = zip(*state.chance_outcomes())
    state.apply_action(actions[categorical(probs, rng)])


def masked_softmax(logits, mask):
    logits = np.where(mask, logits, -np.inf)
    p = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


class Policy:
    """Immutable CPU inference snapshot. Neural weights share the PPO actor layout."""

    def __init__(self, kind, game, policy_id, seed, weights=None):
        self.kind = kind
        self.policy_id = str(policy_id)
        self.seed = int(seed)
        self.game_name = game.name
        self.obs_dim, self.n_actions = game.obs_dim, game.n_actions
        self.encoding = "information_state_tensor" if game.use_information_state else "observation_tensor"
        self.weights = {key: np.array(value, dtype=np.float32, copy=True) for key, value in (weights or {}).items()}
        for weight in self.weights.values():
            weight.flags.writeable = False
        if kind == "lookup":
            self.rows = {x.tobytes(): y for x, y in zip(self.weights["states"], self.weights["actions"], strict=True)}
            if len(self.rows) != len(self.weights["states"]):
                raise ValueError("Ambiguous information state")

    def batch_probs(self, obs, mask):
        if self.kind == "lookup":
            states = np.asarray(obs, dtype=np.float32).reshape(-1, self.obs_dim)
            rows = [self.rows.get(x.tobytes(), np.ones(self.n_actions)) for x in states]
            probs = np.asarray(rows, dtype=float).reshape(mask.shape) * mask
            return probs / probs.sum(axis=-1, keepdims=True)
        if self.kind == "uniform":
            return mask / mask.sum(axis=-1, keepdims=True)
        if self.kind == "rule":
            logits = np.einsum("...i,oi->...o", obs, self.weights["w"]) + self.weights["b"]
        else:
            x = obs
            for layer in ("0", "2", "4"):
                x = np.einsum("...i,oi->...o", x, self.weights[layer + ".weight"]) + self.weights[layer + ".bias"]
                if layer != "4":
                    x = np.maximum(x, 0)
            logits = x
        return masked_softmax(logits.astype(np.float64), mask)

    def probs(self, obs, mask):
        return self.batch_probs(np.asarray(obs), np.asarray(mask, dtype=bool))

    def act(self, obs, mask, rng):
        return categorical(self.probs(obs, mask), rng)


def uniform_policy(game, policy_id):
    return Policy("uniform", game, policy_id, 0)


def rule_policy(game, policy_id, seed):
    # A seeded action bias plus thresholds on legal features yields repeatable styles.
    rng = np.random.default_rng(seed)
    return Policy("rule", game, policy_id, seed, {
        "w": rng.normal(0, .65, (game.n_actions, game.obs_dim)),
        "b": rng.normal(0, 1.4, game.n_actions),
    })


def save_policy(policy, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: getattr(policy, k) for k in ("kind", "policy_id", "seed", "game_name", "obs_dim", "n_actions", "encoding")}
    meta.update(version=1, legal_actions="OpenSpiel legal_actions_mask")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez(stream, meta=json.dumps(meta), **policy.weights)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def load_policy(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta["version"] != 1 or meta["kind"] not in {"uniform", "rule", "mlp", "lookup"}:
            raise ValueError("Unsupported policy checkpoint")
        from types import SimpleNamespace
        spec = SimpleNamespace(name=meta["game_name"], obs_dim=meta["obs_dim"], n_actions=meta["n_actions"],
                               use_information_state=meta["encoding"] == "information_state_tensor")
        return Policy(meta["kind"], spec, meta["policy_id"], meta["seed"], {k: data[k] for k in data.files if k != "meta"})


def play(game, a, b, seed):
    """A's pre-action information and observed events. Chance identities are never features.

    Layout: local state, own action, observed B action, own/other visible flags,
    settled normalized reward, terminal flag. Simultaneous actions are conservatively hidden.
    """
    chance_rng, a_rng, b_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(3)]
    state = game.game.new_initial_state()
    rows = []
    while not state.is_terminal():
        if state.is_chance_node():
            sample_chance(state, chance_rng)
            continue
        row = np.zeros(game.feature_dim, dtype=np.float32)
        row[:game.obs_dim] = game.observe_state(state, 0)
        turn = state.current_player()
        simultaneous = state.is_simultaneous_node()
        actions = []
        for player, policy, rng in ((0, a, a_rng), (1, b, b_rng)):
            if simultaneous or turn == player:
                action = policy.act(*game.inputs(state, player), rng)
                actions.append(int(action))
                if player == 0 or (game.name in ("kuhn_poker", "leduc_poker") and not simultaneous):
                    row[game.obs_dim + player * game.n_actions + action] = 1
                    row[-4 + player] = 1
        if simultaneous:
            state.apply_actions(actions)
        else:
            state.apply_action(actions[0])
        rows.append(row)
    reward = float(state.returns()[0] / game.scale)
    if not rows:
        rows.append(np.zeros(game.feature_dim, dtype=np.float32))
    rows[-1][-2:] = (reward, 1)
    return np.stack(rows), reward


def _batch_probs(policy, obs, mask):
    if hasattr(policy, "batch_probs"):
        return policy.batch_probs(obs, mask)
    return np.stack([policy.probs(o, m) for o, m in zip(obs, mask)])


class _ExactTree:
    """Pre-index the public game tree once; independently index each player's information sets."""
    def __init__(self, game):
        self.inputs = [[], []]
        ids = [{}, {}]
        self.levels = []
        current = [game.game.new_initial_state()]
        self.leaves = 0
        while current:
            children, edges, terminals = [], [], []
            for parent, state in enumerate(current):
                if state.is_terminal():
                    terminals.append((parent, state.returns()[0] / game.scale))
                    self.leaves += 1
                    continue
                if state.is_chance_node():
                    actions = state.chance_outcomes()
                    p, info = 2, 0
                else:
                    p = state.current_player()
                    key = state.information_state_string(p)
                    if key not in ids[p]:
                        ids[p][key] = len(self.inputs[p])
                        self.inputs[p].append(game.inputs(state, p))
                    info = ids[p][key]
                    actions = [(action, 1.) for action in state.legal_actions()]
                for action, weight in actions:
                    edges.append((parent, p, info, action, weight))
                    children.append(state.child(action))
            parent, player, info, action, weight = (np.array(v) for v in (zip(*edges) if edges else ([],)*5))
            ti, tr = (np.array(v) for v in (zip(*terminals) if terminals else ([],)*2))
            categories = [(np.flatnonzero(player == p), info[player == p].astype(int), action[player == p].astype(int)) for p in (0, 1)]
            self.levels.append((ti.astype(int), tr, parent.astype(int), weight, categories))
            current = children
        self.inputs = [(np.stack(obs), np.stack(mask)) for obs, mask in (zip(*items) for items in self.inputs)]
        from weakref import WeakKeyDictionary
        self.cache = [WeakKeyDictionary(), WeakKeyDictionary()]

    def evaluate(self, a, b):
        tables = []
        for player, policy in enumerate((a, b)):
            cache = self.cache[player]
            if isinstance(policy, Policy) and policy in cache:
                table = cache[policy]
            else:
                table = _batch_probs(policy, *self.inputs[player])
                if isinstance(policy, Policy):
                    cache[policy] = table
            tables.append(table)
        mean = second = 0.
        reach = np.ones(1)
        for terminal, reward, parent, chance, categories in self.levels:
            mean += np.dot(reach[terminal], reward)
            second += np.dot(reach[terminal], reward**2)
            reach = reach[parent] * chance
            for table, (idx, info, action) in zip(tables, categories):
                reach[idx] *= table[info, action]
        return float(mean), float(max(0, second - mean**2)), self.leaves


def payoff(game, a, b, seed, episodes, exact=False):
    if exact:
        return game.exact_tree.evaluate(a, b)
    if episodes < 1:
        raise ValueError("episodes must be positive")
    rng = np.random.default_rng(seed)
    values = [play(game, a, b, int(s))[1] for s in rng.integers(2**63, size=episodes, dtype=np.uint64)]
    return float(np.mean(values)), float(np.var(values, ddof=1)) if episodes > 1 else 0., episodes
