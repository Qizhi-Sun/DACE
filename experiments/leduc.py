"""Sampled Leduc batches shared by paired PPO ablations and online evaluations."""

from functools import partial

import numpy as np

from dace.poker import PokerSampler
from dace.ppo import Batch, Episode, Rollout


def actions(cdf, u):
    return (cdf[:, :-1] <= (u * cdf[:, -1])[:, None]).sum(axis=1)


class LeducSampler(PokerSampler):
    def __init__(self, game):
        if game.name != "leduc_poker":
            raise ValueError("Expected Leduc poker")
        super().__init__(game)
        self._batch_inputs = [None, None]

    def inputs_for(self, ids, side=0):
        cache = self._batch_inputs[side]
        if cache is None or len(cache[0]) <= ids.max():
            cache = tuple(map(np.stack, zip(*self.inputs[side])))
            self._batch_inputs[side] = cache
        return cache[0][ids], cache[1][ids]

    def rollout_factory(self):
        return partial(LeducRollout, sampler=self)


class LeducRollout(Rollout):
    """One on-policy update per decision batch. No enumerated payoffs.

    Generate independent complete episodes in parallel and consume them in
    episode order, stopping exactly at the decision budget. Bootstrap only
    the final incomplete hand. Unused sampled suffixes never enter PPO.
    """

    def __init__(self, *args, sampler, **kwargs):
        super().__init__(*args, **kwargs)
        if self.player not in (0, 1) or self.trace or not self.opponents:
            raise ValueError("Only supports fixed-seat best responses to fixed opponents")
        self.sim = sampler
        self.cdfs = None
        self.reference_table = None

    def reference_rows(self, reference):
        """Cache frozen PSD action probabilities for the sampled information states."""
        n = len(self.sim.inputs[self.player])
        if self.reference_table is None or len(self.reference_table) < n:
            obs, masks = self.sim.inputs_for(np.arange(n), self.player)
            self.reference_table = np.stack(
                [p.batch_probs(obs, masks) for p in reference], axis=1
            )
        return self.reference_table[self.batch_ids]

    def collect(self, target, num_envs, final):
        sim = self.sim
        ids = self.reset_rng.choice(len(self.opponents), size=target, p=self.weights)
        nodes = np.zeros(target, dtype=int)
        lens = np.zeros(target, dtype=int)
        histories = []
        first_steps, decision_nodes = [], []
        while True:
            turns = sim.turn[nodes]
            live = np.flatnonzero(turns != -2)
            if not len(live):
                break
            selected = np.zeros(target, dtype=int)
            for side, rng in (
                (-1, self.chance_rng),
                (self.player, self.action_rng),
                (1 - self.player, self.opponent_rng),
            ):
                ix = np.flatnonzero(turns == side)
                if not len(ix):
                    continue
                info = sim.info[nodes[ix]]
                if side == -1:
                    cdf = sim.chance[nodes[ix]]
                elif side != self.player:
                    if self.cdfs is None or self.cdfs.shape[1] <= info.max():
                        self.cdfs = np.stack([sim.table(o, side) for o in self.opponents])
                    cdf = self.cdfs[ids[ix], info]
                else:
                    probs, logp, value = self.network(*sim.inputs_for(info, side))
                    cdf = np.cumsum(probs, axis=1, dtype=float)
                selected[ix] = actions(cdf, rng.random(len(ix)))
                if side == self.player:
                    histories.append(
                        (ix, info, selected[ix], value, logp[np.arange(len(ix)), selected[ix]])
                    )
                    first_steps.append(lens[ix].copy())
                    decision_nodes.append(nodes[ix])
            nodes[live] = sim.step(nodes[live], selected[live])
            lens[live] += 1
        # Stable ordering preserves the time order within a hand.
        games, infos, acts, values, logps = map(np.concatenate, zip(*histories))
        order = np.argsort(games, kind="stable")
        use = order[:target]
        lengths = np.bincount(games[use])
        if (lengths == 0).any() or len(use) != target:
            raise AssertionError("Learner must act in every Leduc hand")
        n = len(lengths)
        cut = len(order) > target and games[order[target]] == n - 1
        rewards = np.zeros(target)
        rewards[lengths.cumsum() - 1] = (1 - 2 * self.player) * sim.reward[nodes[:n]]
        if cut:
            rewards[-1] = 0.0
            nxt = order[target]
            lens[n - 1] = np.concatenate(first_steps)[nxt]
            # The state for a truncated hand must itself be nonterminal.
            nodes[n - 1] = np.concatenate(decision_nodes)[nxt]
        self.batch_ids = infos[use]
        obs, masks = sim.inputs_for(self.batch_ids, self.player)
        batch = Batch(
            obs=obs,
            masks=masks,
            actions=acts[use],
            values=values[use],
            logps=logps[use],
            rewards=rewards,
        )
        start = 0
        for i, size in enumerate(lengths):
            batch.episodes.append(
                Episode(
                    sim.states[nodes[i]],
                    self.player,
                    ids[i],
                    range(start, start + size),
                    rewards[start + size - 1],
                )
            )
            start += size
        if cut:
            batch.episodes[-1].bootstrap = float(values[nxt])
        self.counts += np.bincount(ids[:n], minlength=len(self.opponents))
        self.env_steps += int(lens[:n].sum())
        self.episodes += n - int(cut)
        return batch
