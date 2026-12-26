"""Leduc sampling and legal continuation switches. No game-value oracle."""

import numpy as np
from scipy import sparse
from dace.engine import Policy


class Sequences:
    """Index only visited information states. Every index is an own-action prefix."""

    def __init__(self):
        self.nodes = {}
        self.groups = {}
        self.previous = []
        self.group = [-1]
        self.card = [-1]

    def visit(self, state, game, parent):
        side = state.current_player()
        info = state.information_state_string(side)
        if info not in self.nodes:
            actions = state.legal_actions()
            ids = np.arange(len(self.group), len(self.group) + len(actions))
            prior = self.group[parent]
            card = int(info.split("[Private: ")[1].split("]")[0])
            if prior < 0 and "[Public:" in info:
                # The first post-board action of the other player must not
                # influence which continuation is chosen at the board.
                key = (card, info.split("[Public: ")[1].split("[Round2:")[0])
                if key not in self.groups:
                    self.groups[key] = len(self.previous)
                    self.previous.append(parent)
                prior = self.groups[key]
                if self.previous[prior] != parent:
                    raise ValueError("Inconsistent prefix")
            self.group.extend([prior] * len(ids))
            self.card.extend([card] * len(ids))
            self.nodes[info] = (parent, ids, actions, game.inputs(state, side))
        old, ids, actions, _ = self.nodes[info]
        if parent != old:
            raise ValueError("Lost perfect recall")
        return ids, actions

    def plans(self, policies):
        obs, mask = map(np.stack, zip(*(row[3] for row in self.nodes.values())))
        probs = np.stack([a.batch_probs(obs, mask) for a in policies], axis=-1)
        z = np.ones((len(self.group), len(policies)))
        for row, (parent, ids, actions, _) in zip(probs, self.nodes.values()):
            z[ids] = row[actions] * z[parent]
        return z.T

    def actor(self, game, plan, name):
        observations = []
        rows = []
        for _, ids, acts, (obs, _) in self.nodes.values():
            row = np.zeros(game.n_actions)
            values = plan[ids]
            row[acts] = values / values.sum() if values.sum() > 1e-12 else 1 / len(ids)
            observations.append(obs)
            rows.append(row)
        return Policy("lookup", game, name, 0, dict(states=observations, actions=rows))

    def combine(self, Q, D, mode="board", head=None):
        """Maximize each row of D using only the switching player's information."""
        if mode == "whole":
            return Q[(D @ Q.T).argmax(1)]
        groups = np.asarray(self.group)
        cards = np.asarray(self.card)
        pre = np.asarray(self.previous, dtype=int)
        early = groups < 0
        if mode == "private":
            early = np.ones_like(early)
        elif mode not in ("board", "both"):
            raise ValueError(mode)
        scores = D[:, early] @ Q[:, early].T
        result = np.zeros_like(D)
        for j, b in enumerate(pre if mode != "private" else []):
            ix = np.flatnonzero(groups == j)
            ok = Q[:, b] > 1e-6
            if not ok.any():
                ok = Q[:, b] > 0
                if not ok.any():
                    continue
            tails = Q[ok][:, ix] / Q[ok, b, None]
            value = D[:, ix] @ tails.T
            result[:, ix] = tails[value.argmax(1)]
            scores += value.max(1)[:, None] * Q[:, b]
        if mode in ("private", "both"):
            starts = np.ones_like(D)
            for card in np.unique(cards[1:]):
                ix = cards == card
                if mode == "both":
                    # Tail choices depend on the target, not on the prefix.
                    prefix = ix & early
                    local = D[:, prefix] @ Q[:, prefix].T
                    for j in np.flatnonzero(cards[pre] == card):
                        sub = groups == j
                        local += (D[:, sub] * result[:, sub]).sum(1)[:, None] * Q[
                            :, pre[j]
                        ]
                else:
                    local = D[:, ix] @ Q[:, ix].T
                starts[:, ix] = Q[local.argmax(1)][:, ix]
        else:
            starts = (
                Q[scores.argmax(1)] if head is None else np.broadcast_to(head, D.shape)
            )
        result[:, early] = starts[:, early]
        result[:, ~early] *= starts[:, pre[groups[~early]]]
        return result


class Samples:
    """Independent search/estimation draws, common random numbers across arms."""

    def __init__(self, game, hands, key):
        self.game = game
        self.sides = [Sequences(), Sequences()]
        rng = np.random.default_rng(key)
        leaves = []

        def walk(state, count, seq, weight):
            if state.is_terminal():
                leaves.append(
                    (*seq, count * state.returns()[0] / game.scale / (weight * hands))
                )
                return
            chance = state.is_chance_node()
            if chance:
                actions, probs = zip(*state.chance_outcomes())
            else:
                side = state.current_player()
                ids, actions = self.sides[side].visit(state, game, seq[side])
                probs = np.array([0.22 if a == 0 else 1.0 for a in actions])
                probs /= probs.sum()
            # Batched i.i.d. hands. Do not inspect unvisited continuations.
            for j, size in enumerate(rng.multinomial(count, probs)):
                if not size:
                    continue
                child = seq.copy()
                if not chance:
                    child[side] = ids[j]
                walk(
                    state.child(actions[j]),
                    size,
                    child,
                    weight if chance else weight * probs[j],
                )

        samples = []
        for _ in range(2):
            leaves.clear()
            walk(game.game.new_initial_state(), hands, [0, 0], 1.0)
            samples.append(tuple(map(np.asarray, zip(*leaves))))
        shape = tuple(len(s.group) for s in self.sides)
        self.search, self.estimate = [
            sparse.csr_matrix((w, (x, y)), shape=shape) for x, y, w in samples
        ]
