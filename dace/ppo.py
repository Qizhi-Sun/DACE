"""Batched on-policy response oracles, including the PSD-PSRO objective (Yao et al., 2023)."""
from collections import defaultdict
from dataclasses import dataclass, field
import time

import numpy as np
import torch
from torch import nn

from .engine import Policy, _batch_probs, categorical, sample_chance


def _mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, outputs))


class ActorCritic(nn.Module):
    def __init__(self, game):
        super().__init__()
        self.actor = _mlp(game.obs_dim, game.n_actions)
        self.critic = _mlp(game.obs_dim, 1)

    def forward(self, obs, mask):
        logits = self.actor(obs).masked_fill(~mask, torch.finfo(obs.dtype).min)
        return torch.distributions.Categorical(logits=logits), self.critic(obs).squeeze(-1)


@dataclass
class Episode:
    state: object
    seat: int
    opponent: int
    indices: list = field(default_factory=list)
    last_return: float = 0.
    bootstrap: float = 0.
    opponent_trace: list = field(default_factory=list)


@dataclass
class Batch:
    obs: list = field(default_factory=list)
    masks: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    values: list = field(default_factory=list)
    logps: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    episodes: list = field(default_factory=list)


class Rollout:
    def __init__(self, game, model, device, opponents, weights, player, streams, trace=False):
        self.game, self.model, self.device = game, model, device
        self.opponents, self.weights, self.player = opponents, weights, player
        self.chance_rng, self.action_rng, self.opponent_rng, self.reset_rng = streams
        self.counts = np.zeros(len(opponents), dtype=int)
        self.env_steps = self.episodes = 0
        self.trace = trace

    def reset(self):
        seat = self.player if self.player is not None else int(self.reset_rng.integers(2))
        index = categorical(self.weights, self.reset_rng) if self.opponents else -1
        if index >= 0:
            self.counts[index] += 1
        return Episode(self.game.game.new_initial_state(), seat, index)

    @torch.no_grad()
    def network(self, obs, mask):
        dist, v = self.model(torch.as_tensor(obs, device=self.device), torch.as_tensor(mask, device=self.device))
        return dist.probs.cpu().numpy(), dist.logits.cpu().numpy(), v.cpu().numpy()

    def opponent_actions(self, episodes):
        by_index = defaultdict(list)
        for episode in episodes:
            by_index[episode.opponent].append(episode)
        result = {}
        for index, group in by_index.items():
            inputs = [self.game.inputs(e.state, 1 - e.seat) for e in group]
            obs, masks = (np.stack(x) for x in zip(*inputs))
            probs = (self.network(obs, masks)[0] if index == -1
                     else _batch_probs(self.opponents[index], obs, masks))
            for episode, p, inputs_at_step in zip(group, probs, inputs):
                result[id(episode)] = categorical(p, self.opponent_rng)
                if self.trace:
                    episode.opponent_trace.append((*inputs_at_step, result[id(episode)]))
        return result

    def advance_to_learner(self, episodes):
        while True:
            opponent_turns = []
            for e in episodes:
                while e.state.is_chance_node():
                    sample_chance(e.state, self.chance_rng)
                    self.env_steps += 1
                if not (e.state.is_terminal() or e.state.is_simultaneous_node() or e.state.current_player() == e.seat):
                    opponent_turns.append(e)
            if not opponent_turns:
                return
            actions = self.opponent_actions(opponent_turns)
            for e in opponent_turns:
                e.state.apply_action(actions[id(e)])
                self.env_steps += 1

    def collect(self, target, num_envs, final):
        batch = Batch()
        bound = self.game.game.max_game_length()
        # Whole episodes give PSD its trajectory-level distance. Only the last
        # budget remainder may truncate an episode; bootstrap its critic target.
        while len(batch.actions) < target:
            remaining = target - len(batch.actions)
            if not final and remaining < bound and batch.actions:
                break
            wave = [self.reset() for _ in range(min(num_envs, max(1, remaining // bound)))]
            self.advance_to_learner(wave)
            batch.episodes.extend(wave)
            active = [e for e in wave if not e.state.is_terminal()]
            while active and len(batch.actions) < target:
                active = active[:target - len(batch.actions)]
                obs, masks = (np.stack(x) for x in zip(*(self.game.inputs(e.state, e.seat) for e in active)))
                scores, logps, values = self.network(obs, masks)
                joint = self.opponent_actions([e for e in active if e.state.is_simultaneous_node()])
                for j, e in enumerate(active):
                    action = categorical(scores[j], self.action_rng)
                    e.indices.append(len(batch.actions))
                    batch.actions.append(action)
                    batch.obs.append(obs[j])
                    batch.masks.append(masks[j])
                    batch.logps.append(logps[j, action])
                    batch.values.append(values[j])
                    batch.rewards.append(0.)
                    if e.state.is_simultaneous_node():
                        actions = [action, joint[id(e)]]
                        e.state.apply_actions(actions if e.seat == 0 else actions[::-1])
                    else:
                        e.state.apply_action(action)
                    self.env_steps += 1
                self.advance_to_learner(active)
                for e in active:
                    returned = e.state.returns()[e.seat] / self.game.scale
                    batch.rewards[e.indices[-1]] = returned - e.last_return
                    e.last_return = returned
                active = [e for e in active if not e.state.is_terminal()]
            if active:
                inputs = [self.game.inputs(e.state, e.seat) for e in active]
                obs, masks = (np.stack(x) for x in zip(*inputs))
                for e, value in zip(active, self.network(obs, masks)[2]):
                    e.bootstrap = float(value)
            self.episodes += sum(e.state.is_terminal() for e in wave)
        return batch


def _hull_distance(members, reaches, hull, current, weights, device):
    """Evaluate all candidate mixtures together, preserving one winner per rollout."""
    p, r, h, pi, w = [torch.as_tensor(a, dtype=torch.float64, device=device)
                      for a in (members, reaches, hull, current, weights)]
    # Each candidate is conditioned on the player's own action prefix.
    denom = (r @ h.T).clamp_min(1e-300)
    mass = (r[:, :, None] * p).transpose(1, 2).contiguous()
    probs = (mass.flatten(0, 1) @ h.T).view(len(p), p.shape[2], len(h))
    log_q = (probs / denom[:, None, :]).clamp_min(1e-30).log()
    kl = (pi[:, :, None] * (pi.clamp_min(1e-30).log()[:, :, None] - log_q)).sum(1)
    scores = (w @ kl) / w.sum()
    i = scores.argmin()
    return (log_q[:, :, i].cpu().numpy(), kl[:, i].cpu().numpy(),
            weights / weights.mean(), float(scores[i]))


def _psd(batch, reference, hull, current, obs, masks, *, members=None, accelerator=None):
    """Realization-equivalent candidate hull policies, Eq. (14) and Appendix C.

    A sampled convex combination of sequence-form vectors has state-specific
    mixture weights proportional to each member's own prefix reach.
    """
    if members is None:
        members = np.stack([_batch_probs(pi, obs, masks) for pi in reference], axis=1)
    reaches = np.empty(members.shape[:2])
    episode_weights = np.zeros(len(obs))
    for e in batch.episodes:
        log_reach = np.zeros(len(reference))
        for idx in e.indices:
            reaches[idx] = np.exp(log_reach - np.max(log_reach))
            log_reach += np.log(members[idx, :, batch.actions[idx]].clip(1e-30))
            episode_weights[idx] = 1 / len(e.indices)
    if accelerator:
        return _hull_distance(members, reaches, hull, current, episode_weights, accelerator)
    # Candidate choice is shared across the rollout, never minimized per state.
    best_score, best_log_probs, best_kl = np.inf, None, None
    current_log = np.log(current.clip(1e-30))
    for weights in hull:
        posterior = reaches * weights
        posterior /= np.maximum(posterior.sum(axis=1, keepdims=True), 1e-300)
        q = np.einsum("tn,tna->ta", posterior, members).clip(1e-30)
        log_q = np.log(q)
        kl = (current * (current_log - log_q)).sum(axis=1)
        score = np.average(kl, weights=episode_weights)
        if score < best_score:
            best_score, best_log_probs, best_kl = score, log_q, kl
    return best_log_probs, best_kl, episode_weights / episode_weights.mean(), float(best_score)


def conditional_weights(episodes, actors, anchor, mixture):
    """Posterior difference P(anchor | trajectory) - P(mixture | trajectory).

    Only the frozen actors' likelihoods differ between branches. A single actor
    generates the whole hand, so sum log probabilities before mixing actors.
    """
    anchor, mixture = map(np.asarray, (anchor, mixture))
    active = np.flatnonzero(anchor + mixture)
    lengths = [len(ep.opponent_trace) for ep in episodes]
    if not sum(lengths):
        return np.zeros(len(episodes))
    obs, masks, actions = map(np.stack, zip(*(row for ep in episodes for row in ep.opponent_trace)))
    ids = np.repeat(np.arange(len(episodes)), lengths)
    log_lik = np.zeros((len(episodes), len(active)))
    for k, i in enumerate(active):
        probs = _batch_probs(actors[i], obs, masks)[np.arange(len(ids)), actions]
        with np.errstate(divide="ignore"):
            np.add.at(log_lik[:, k], ids, np.log(probs))
    top = log_lik.max(axis=1, keepdims=True)
    if not np.isfinite(top).all():
        raise ValueError("No active policy supports the sampled trajectory")
    likelihood = np.exp(log_lik - top)
    left, right = likelihood @ anchor[active], likelihood @ mixture[active]
    return (left - right) / (left + right)


def _advantages(batch, gamma, gae_lambda):
    advantages = np.zeros(len(batch.actions), np.float32)
    for episode in batch.episodes:
        next_value = episode.bootstrap
        gae = 0.
        for t in reversed(episode.indices):
            delta = batch.rewards[t] + gamma * next_value - batch.values[t]
            gae = delta + gamma * gae_lambda * gae
            advantages[t] = gae
            next_value = batch.values[t]
    return advantages


def _train(game, opponents, probs, player, steps, seed, cfg, policy_id, own_population,
           *, reward_signs=None, branches=None, rollout_factory=Rollout, continuation=None):
    started = time.perf_counter()
    if steps <= 0:
        raise ValueError("steps must be positive")
    ppo = dict(lr=3e-4, gamma=1., gae_lambda=.95, clip=.2, entropy_coef=.01, value_coef=.5,
               max_grad_norm=.5, rollout=2048, minibatch=256, epochs=4, num_envs=64)
    ppo.update(cfg.get("ppo", {}))
    if min(ppo[k] for k in ("rollout", "minibatch", "epochs", "num_envs")) < 1:
        raise ValueError("PPO batch sizes and epochs must be positive")
    torch.set_num_threads(cfg.get("torch_threads", 1))
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    streams = np.random.SeedSequence(seed).spawn(7)
    net_seed = int(streams[0].generate_state(1)[0])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(net_seed)
        model = ActorCritic(game)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo["lr"])
    # New rollout streams, same actor, critic and Adam moments across training segments.
    if continuation:
        model.load_state_dict(continuation["model"])
        optimizer.load_state_dict(continuation["optimizer"])
    rngs = [np.random.default_rng(s) for s in streams[1:]]
    rollout = rollout_factory(game, model, device, opponents, probs, player, rngs[:4], trace=branches is not None)
    def snapshot():
        return Policy("mlp", game, policy_id, seed,
                      {k: v.detach().cpu().numpy() for k, v in model.actor.state_dict().items()})
    order_rng, psd_rng = rngs[4:]
    psd_cfg = cfg.get("psd", {})
    weight = psd_cfg.get("weight", cfg.get("psd_weight", .1))
    if own_population:
        n = len(own_population)
        hull = np.concatenate([np.eye(n), psd_rng.dirichlet(np.ones(n), size=psd_cfg.get("samples", 16))])
    actual_steps = updates = truncations = 0
    rollout_seconds = optimization_seconds = 0.
    psd_scores = []
    def synchronized_time():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    while actual_steps < steps:
        target = min(steps - actual_steps, ppo["rollout"])
        begin_collection = synchronized_time()
        batch = rollout.collect(target, ppo["num_envs"], final=target == steps - actual_steps)
        rollout_seconds += synchronized_time() - begin_collection
        truncations += sum(not episode.state.is_terminal() for episode in batch.episodes)
        size = len(batch.actions)
        if branches is not None:
            # Commit the conditional reward only at settlement. A truncated
            # final trajectory uses the critic bootstrap, never a future label.
            weights = conditional_weights(batch.episodes, opponents, *branches)
            batch.rewards = [0.] * size
            for ep, weight in zip(batch.episodes, weights):
                if ep.indices and ep.state.is_terminal():
                    batch.rewards[ep.indices[-1]] = -weight * ep.last_return
        elif reward_signs is not None:
            # Sign depends on the sampled opponent, never on a feature seen by B.
            # The critic already predicts the signed return, including bootstraps.
            for ep in batch.episodes:
                for idx in ep.indices:
                    batch.rewards[idx] *= reward_signs[ep.opponent]
        obs, masks = np.stack(batch.obs), np.stack(batch.masks)
        if own_population:
            current = rollout.network(obs, masks)[0].astype(np.float64)
            accel = cfg.get("psd_device")
            table = (rollout.reference_rows(own_population)
                     if accel and hasattr(rollout, "reference_rows") else None)
            log_q, kl, episode_weights, score = _psd(
                batch, own_population, hull, current, obs, masks, members=table, accelerator=accel)
            for episode in batch.episodes:
                if episode.indices and episode.state.is_terminal():
                    batch.rewards[episode.indices[-1]] += weight * np.mean(kl[episode.indices])
            log_q = torch.as_tensor(log_q, dtype=torch.float32, device=device)
            episode_weights = torch.as_tensor(episode_weights, dtype=torch.float32, device=device)
            psd_scores.append(score)
        advantages = _advantages(batch, ppo["gamma"], ppo["gae_lambda"])
        returns = torch.as_tensor(advantages + np.asarray(batch.values), device=device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        observations, mask_tensor, actions, old_logp, adv = (
            torch.as_tensor(np.asarray(v), device=device) for v in (obs, masks, batch.actions, batch.logps, advantages)
        )
        begin_optimization = synchronized_time()
        for _ in range(ppo["epochs"]):
            order = order_rng.permutation(size)
            for start in range(0, size, ppo["minibatch"]):
                idx = torch.as_tensor(order[start:start + ppo["minibatch"]], device=device)
                dist, value = model(observations[idx], mask_tensor[idx])
                ratio = torch.exp(dist.log_prob(actions[idx]) - old_logp[idx])
                clipped = ratio.clamp(1 - ppo["clip"], 1 + ppo["clip"])
                loss = (-torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
                        + ppo["value_coef"] * (value - returns[idx]).square().mean()
                        - ppo["entropy_coef"] * dist.entropy().mean())
                if own_population:
                    # Direct gradient of the trajectory-averaged KL, Eq. (17).
                    kl_grad = (dist.probs * (dist.logits - log_q[idx])).sum(-1)
                    loss = loss - weight * (episode_weights[idx] * kl_grad).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), ppo["max_grad_norm"])
                optimizer.step()
                updates += 1
        optimization_seconds += synchronized_time() - begin_optimization
        actual_steps += size
    frozen = snapshot()
    if continuation is not None:
        continuation.update(model=model.state_dict(), optimizer=optimizer.state_dict())
    elapsed = time.perf_counter() - started
    stats = {"actual_steps": actual_steps, "env_steps": rollout.env_steps, "episodes": rollout.episodes,
             "opponent_counts": rollout.counts.tolist(), "elapsed_seconds": elapsed, "updates": updates,
             "truncated_episodes": truncations, "rollout_seconds": rollout_seconds,
             "optimization_seconds": optimization_seconds,
             "device": str(device), "gpu_hours": elapsed / 3600 if device.type == "cuda" else 0.,
             "psd_mean_kl": float(np.mean(psd_scores)) if psd_scores else 0.}
    return frozen, stats


def train_br(game, opponents, probs, player, steps, seed, cfg, policy_id, own_population=None,
             *, rollout_factory=Rollout, continuation=None):
    probs = np.asarray(probs, dtype=np.float64)
    if player not in (0, 1) or not len(opponents) or len(probs) != len(opponents):
        raise ValueError("BR needs a player seat and aligned opponents/weights")
    if not np.isfinite(probs).all() or np.any(probs < 0) or probs.sum() <= 0:
        raise ValueError("Opponent weights must be finite, nonnegative, and have positive mass")
    return _train(game, opponents, probs / probs.sum(), player, steps, seed, cfg, policy_id, own_population,
                  rollout_factory=rollout_factory, continuation=continuation)


def train_relative_rival(game, actors, anchor, mixture, steps, seed, cfg, policy_id,
                         *, rollout_factory=Rollout, continuation=None):
    """B maximizes half of u(anchor,B) - u(mixture,B), without observing the branch."""
    reward = cfg.get("relative_reward", "signed")
    if reward == "conditional":
        return _train(game, actors + actors, np.r_[anchor, mixture] * .5, 1, steps,
                      seed, cfg, policy_id, None, branches=(anchor, mixture),
                      rollout_factory=rollout_factory, continuation=continuation)
    if reward != "signed":
        raise ValueError(f"Unknown relative reward: {reward}")
    return _train(game, actors + actors, np.r_[anchor, mixture] * .5, 1, steps,
                  seed, cfg, policy_id, None, reward_signs=np.repeat([-1., 1.], len(actors)),
                  rollout_factory=rollout_factory, continuation=continuation)


def train_selfplay(game, steps, seed, cfg, policy_id):
    """Both seats use one on-policy network; train from a random seat per episode."""
    return _train(game, [], None, None, steps, seed, cfg, policy_id, None)
