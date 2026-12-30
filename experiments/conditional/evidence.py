"""Offline sampled public outcomes; deployment sees only completed visible events."""

import numpy as np
from scipy import sparse
from dace.lp import nash
from .sampling import Sequences
from .solver import RiskLP


def evidence(game, warm, train, hands, key):
    # Stratified categorical counts from the exploration sampler. A terminal event
    # contains P0's own observation with perfect recall, last action and settlement.
    # For a fixed trace, own behavior factors cancel in Bayes' rule. Divide the
    # exploration P1 reach out, then multiply by each hypothesis's P1 reach.
    if (
        game.name != "leduc_poker"
        or not game.use_information_state
        or not train
        or hands < 1
    ):
        raise ValueError(
            "Expected Leduc, a nonempty training bank and positive sample size"
        )
    rng = np.random.default_rng(key)
    rival = Sequences()
    leaves = []
    keys = {}

    def walk(state, count, seq, weight, prev=None):
        if state.is_terminal():
            obs, side, a = prev
            row = np.zeros(game.feature_dim, dtype=np.float32)
            row[: game.obs_dim] = obs
            row[game.obs_dim + side * game.n_actions + a] = 1
            row[-4 + side] = 1
            row[-2:] = [state.returns()[0] / game.scale, 1]
            ix = keys.setdefault(row.tobytes(), len(keys))
            leaves.append((ix, seq, count / weight))
            return
        if state.is_chance_node():
            actions, p = zip(*state.chance_outcomes())
            for a, n in zip(actions, rng.multinomial(count, p)):
                if n:
                    walk(state.child(a), n, seq, weight, prev)
            return
        side = state.current_player()
        obs = game.observe_state(state, 0)
        actions = state.legal_actions()
        if side:
            ids, actions = rival.visit(state, game, seq)
        prob = np.array([0.22 if a == 0 else 1.0 for a in actions])
        prob /= prob.sum()
        for j, n in enumerate(rng.multinomial(count, prob)):
            if n:
                a = actions[j]
                walk(
                    state.child(a),
                    n,
                    ids[j] if side else seq,
                    weight * prob[j] if side else weight,
                    (obs, side, a),
                )

    walk(game.game.new_initial_state(), hands, 0, 1.0)
    x, y, z = zip(*leaves)
    observations = sparse.csr_matrix((z, (x, y)), shape=(len(keys), len(rival.group)))
    # A distinct hypothesis for an empirical equilibrium, obtained from this
    # training seed only. Other train policies model deviations from the target library.
    _, y, _ = nash(warm.M)
    plans = np.vstack(
        [rival.plans(warm.T), y @ rival.plans(warm.Q), rival.plans(train)]
    )
    values = observations @ plans.T
    values = np.column_stack([values, values.mean(1)])
    values = values / values.max(1, keepdims=True)
    values = np.vstack([values, np.ones(values.shape[1])])
    return keys, values


class EvidenceSelector:
    """Prepare LP mixtures offline and update beliefs only from visible past hands.

    menu: frozen LP choices with GRU scores only
    belief: weight specialized LPs by the posterior, fall back to GRU for unknowns
    gate: require a majority for one target or the warm equilibrium
    guarded: as gate, price the specialized plans more conservatively
    cautious: use the higher risk price for every plan, without the majority test
    """

    def __init__(self, lookup, rewards, solver, mode):
        if mode not in {"menu", "belief", "gate", "guarded", "cautious"}:
            raise ValueError(mode)
        if solver.cap is not None or not len(solver.extra):
            raise ValueError("Expected priced temporary opponents")
        self.mode = mode
        self.keys, self.likelihood = lookup
        self.k = rewards.shape[1]
        n = self.likelihood.shape[1] - self.k - 1
        if self.k < 1 or n < 1 or len(self.likelihood) != len(self.keys) + 1:
            raise ValueError("Invalid opponent evidence")
        self.start = np.r_[
            np.full(self.k, 1 / (3 * self.k)), 1 / 3, np.full(n, 1 / (3 * n))
        ]

        def solve(price, objectives):
            scorer = RiskLP(solver.loss, solver.bound, solver.extra, price)
            return scorer.batch(objectives)[0]

        price = solver.beta * (2 if mode == "cautious" else 1)
        self.options = solve(price, np.column_stack([rewards, rewards.mean(1)]))
        self.penalty = price * np.maximum(0, (solver.extra @ self.options.T).max(0))
        self.plans = self.options
        if mode == "guarded":
            self.plans = np.vstack([self.options, solve(2 * solver.beta, rewards)])
        if (solver.loss @ self.plans.T).max() > solver.bound + 1e-7:
            raise ArithmeticError("Invalid LP menu")

    def reset(self, count):
        self.mass = np.tile(self.start, (count, 1))

    def observe(self, events, last):
        # Last pre-action information + last action + settlement. No P1 private state.
        ix = np.fromiter(
            (
                self.keys.get(a.tobytes(), -1)
                for a in events[np.arange(len(last)), last]
            ),
            dtype=int,
        )
        post = self.mass * self.likelihood[ix]
        post /= post.sum(1, keepdims=True)
        # A fixed 1/16 chance of a new style prevents irreversible elimination.
        self.mass = (1 - 1 / 16) * post + (1 / 16) * self.start

    def weights(self, predictions):
        idx = (predictions @ self.options.T - self.penalty).argmax(axis=1)
        k = self.k
        supported = self.mass[:, : k + 1]
        use = supported.max(1) > 0.5
        w = np.zeros((len(idx), len(self.plans)))
        if self.mode == "guarded":
            w[use, k + 1 :] = supported[use, :k]
            w[use, k] = supported[use, k]
        elif self.mode == "gate":
            w[use] = supported[use]
        elif self.mode != "menu":
            w[:] = supported
        w[np.arange(len(idx)), idx] += np.maximum(0, 1 - w.sum(1))
        return w

    def select(self, predictions):
        # Convexity preserves all hard constraints from the same frozen model.
        return self.weights(predictions) @ self.plans
