"""Batched interaction. The learner sees only its own inputs, never the opponent id."""

from types import SimpleNamespace
from functools import partial
import numpy as np
import os
from dace.engine import uniform_policy, rule_policy
from dace.ppo import Rollout, Batch, Episode, train_br, train_relative_rival


def dimensions(name, obs, actions):
    return SimpleNamespace(
        name=name, obs_dim=obs, n_actions=actions, use_information_state=True
    )


def sample(prob, u):
    c = prob.cumsum(axis=1, dtype=float)
    return (c[:, :-1] <= u[:, None] * c[:, [-1]]).sum(1)


class End:
    def __init__(self, finished):
        self.finished = finished

    def is_terminal(self):
        return self.finished


class Collector(Rollout):
    def __init__(self, *args, arena, **kw):
        super().__init__(*args, **kw)
        if self.trace:
            raise ValueError("Use signed relative rewards")
        self.arena = arena

    def act(self, ids, x, mask):
        p, logp, v = self.network(x, mask)
        a = sample(p, self.action_rng.random(len(ids)))
        self.steps.append((ids, x, mask, a, logp[np.arange(len(a)), a], v))
        return a

    def reference_rows(self, reference):
        return self.arena.reference(
            reference, self.player, self.last_obs, self.last_mask
        )

    def collect(self, target, num_envs, final):
        self.steps = []
        n = self.arena.wave(target)
        w = self.reset_rng.choice(len(self.opponents), size=n, p=self.weights)
        pools = [[self], self.opponents]
        selected = [np.zeros(n, dtype=int), w]
        if self.player:
            pools.reverse()
            selected.reverse()
        r, _, _ = self.arena.play(pools, selected, self.opponent_rng, learner=self)
        ids, x, m, a, lp, v = map(np.concatenate, zip(*self.steps))
        order = np.argsort(ids, kind="stable")
        take = order[:target]
        if len(take) != target:
            raise ValueError("Insufficient learner decisions")
        sizes = np.bincount(ids[take])
        n = len(sizes)
        partial_hand = len(order) > target and ids[order[target]] == n - 1
        self.counts += np.bincount(w[:n], minlength=len(self.counts))
        self.episodes += n - int(partial_hand)
        self.env_steps += len(ids)
        payout = (1 - 2 * self.player) * r[:n]
        batch = Batch(
            obs=x[take],
            masks=m[take],
            actions=a[take],
            logps=lp[take],
            values=v[take],
            rewards=np.zeros(target, dtype=np.float32),
        )
        self.last_obs, self.last_mask = batch.obs, batch.masks
        start = 0
        for j, size in enumerate(sizes):
            if not size:
                continue
            finished = not (partial_hand and j == n - 1)
            ep = Episode(End(finished), self.player, w[j], range(start, start + size))
            if finished:
                batch.rewards[start + size - 1] = payout[j]
            else:
                ep.bootstrap = float(v[order[target]])
            batch.episodes.append(ep)
            start += size
        return batch


class Arena:
    def __init__(self, name, seat, spec):
        self.name, self.seat, self.spec = name, seat, spec
        self.roles = (seat, 1 - seat)

    def rule(self, side, key=None):
        game = self.games[side]
        policy = (
            uniform_policy(game, "random")
            if key is None
            else rule_policy(game, str(key), key)
        )
        return self.freeze(policy, side)

    def train(
        self,
        side,
        rivals,
        probs,
        key,
        steps,
        *,
        reference=None,
        state=None,
        relative=None,
    ):
        cfg = dict(
            torch_threads=1,
            device=self.device,
            relative_reward="signed",
            ppo=dict(
                rollout=self.spec["rollout"],
                minibatch=self.spec["minibatch"],
                epochs=self.spec["epochs"],
                gae_lambda=0.99,
            ),
        )
        if reference:
            cfg["psd_device"] = os.environ.get("DACE_ACCELERATOR", self.device)
        args = dict(rollout_factory=partial(Collector, arena=self), continuation=state)
        if relative is None:
            pi, stats = train_br(
                self.games[side],
                rivals,
                probs,
                side,
                steps,
                key,
                cfg,
                str(key),
                own_population=reference,
                **args,
            )
        else:
            assert side == 1 and reference is None
            pi, stats = train_relative_rival(
                self.games[side],
                rivals,
                relative,
                probs,
                steps,
                key,
                cfg,
                str(key),
                **args,
            )
        assert stats["actual_steps"] == steps
        return self.freeze(pi, side), stats

    def matrix(self, P, Q, n, key, raw=False):
        """Draw fresh trajectories. No value solver participates in training."""
        rng = np.random.default_rng(key)
        a, b = np.indices((len(P), len(Q))).reshape(2, -1)
        per = max(1, 8192 // n)
        result = []
        for start in range(0, len(a), per):
            ids = [np.repeat(i[start : start + per], n) for i in (a, b)]
            r, _, native = self.play([P, Q], ids, rng)
            values = native if raw else r[:, None]
            result.append(values.reshape(-1, n, values.shape[-1]).mean(1))
        ans = np.concatenate(result).reshape(len(P), len(Q), -1)
        return ans if raw else ans[:, :, 0]
