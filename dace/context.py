"""Offline counterfactual prediction and episode-level online policy reuse."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import os
import time

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from dace.experiment import json_file, stream
from dace.lp import frontier, nash, padded_anchor, relative_floor


def _labels(game, actors, state, seed, repeats, cost=None):
    from dace.engine import play
    values = np.zeros(len(actors))
    for i, actor in enumerate(actors):
        for r in range(repeats):
            clone = state.fork(stream(seed, i, r, 'opponent'))
            trajectory, reward = play(game, actor, clone.policy, stream(seed, i, r, 'game'))
            if cost is not None:
                cost['continuation_decision_steps'] += len(trajectory)
            values[i] += reward
    return values / repeats


def collect(game, actors, opponents, mix, cfg, seed, stats=None):
    from dace.engine import payoff, play
    hp = cfg['context']
    groups = defaultdict(list)
    for opp in opponents:
        groups[opp.family].append(opp)
    if not groups:
        raise ValueError('A context split has no opponents')
    prefixes = set(hp['prefixes'])
    if not prefixes or min(prefixes) < 0 or max(prefixes) >= hp['horizon']:
        raise ValueError('Context prefixes must precede an episode in the match')
    if min(hp['matches'], hp['continuations'], hp['label_episodes']) <= 0:
        raise ValueError('Context simulation budgets must be positive')
    dataset, cache = [], {}
    started = time.monotonic()
    laws = None
    sampler = None
    if not cfg['exact_payoffs'] and getattr(game, 'name', None) in ('kuhn_poker', 'leduc_poker'):
        from dace.poker import PokerSampler
        sampler = PokerSampler(game)
    elif getattr(game, 'name', None) in ('kuhn_poker', 'leduc_poker'):
        from dace.poker import PokerRewardLaws
        laws = PokerRewardLaws(game)
    cost = dict(matches=0, behavior_episodes=0, stationary_sampled_episodes=0,
                stationary_exact_evaluations=0, continuation_episodes=0, actor_labels=0,
                continuation_reward_draws=0, continuation_decision_steps=0,
                behavior_decision_steps=0, reward_law_enumerations=0)
    for family, templates in groups.items():
        for m in range(hp['matches']):
            cost['matches'] += 1
            opp = templates[m % len(templates)]
            key = stream(seed, family, m, opp.identity)
            state = opp.start(stream(key, 'match'))
            rng = np.random.default_rng(stream(key, 'actor'))
            if sampler is not None:
                for rival in (opp.first, opp.second):
                    if rival is not None and rival not in cache:
                        n = hp['label_episodes']
                        cache[rival] = np.asarray([
                            sampler.draw([a], [1.], rival, stream(seed, rival.policy_id, i), n).mean()
                            for i, a in enumerate(actors)])
                        cost['stationary_sampled_episodes'] += n * len(actors)
            elif opp.kind == 'fixed' and opp.identity not in cache:
                if cfg['exact_payoffs']:
                    cost['stationary_exact_evaluations'] += len(actors)
                else:
                    cost['stationary_sampled_episodes'] += hp['label_episodes'] * len(actors)
                cache[opp.identity] = np.array([
                    payoff(game, actor, opp.first, stream(seed, 'labels', opp.identity, i),
                           hp['label_episodes'], exact=cfg['exact_payoffs'])[0]
                    for i, actor in enumerate(actors)])
            history = []
            for t in range(hp['horizon']):
                if t in prefixes:
                    label_seed = stream(key, 'labels', t)
                    repeats = hp['continuations']
                    if sampler is not None:
                        target = sum(p * cache[rival] for rival, p in state.next_policy_distribution())
                    elif opp.kind == 'fixed':
                        target = cache[opp.identity]
                    elif laws is not None:
                        target = laws.draw_labels(actors, state, label_seed, repeats)
                        cost['continuation_reward_draws'] += len(actors) * repeats
                    else:
                        target = _labels(game, actors, state, label_seed, repeats, cost)
                        cost['continuation_episodes'] += len(actors) * repeats
                    dataset.append((tuple(history), target))
                    cost['actor_labels'] += len(actors)
                actor = int(rng.choice(len(actors), p=mix))
                trajectory, reward = play(game, actors[actor], state.policy, stream(key, 'play', t))
                history.append((trajectory, actor, reward))
                cost['behavior_episodes'] += 1
                cost['behavior_decision_steps'] += len(trajectory)
                state.update(None, reward)
    if stats is not None:
        if laws is not None:
            cost['reward_law_enumerations'] = len(laws.pairs)
        stats.update(cost, seconds=time.monotonic()-started,
                     opponents=[dict(identity=o.identity, lineage=o.lineage, family=o.family)
                                for o in opponents])
    return dataset


class Predictor(nn.Module):
    def __init__(self, features, n, hidden, id_dim):
        super().__init__()
        self.embedding = nn.Embedding(n, id_dim)
        self.step_net = nn.Sequential(nn.Linear(features, 64), nn.ReLU())
        self.episode = nn.GRU(64, 64, batch_first=True)
        self.match = nn.GRU(64 + id_dim + 1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + id_dim, 128), nn.ReLU(),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    @property
    def device(self):
        return self.embedding.weight.device

    def initial(self, batch):
        return self.embedding.weight.new_zeros(batch, self.match.hidden_size)

    def summaries(self, events):
        trajectories, actions, rewards = zip(*events)
        steps = [torch.as_tensor(t, dtype=torch.float32) for t in trajectories]
        lengths = torch.tensor([len(t) for t in steps], device=self.device)
        padded = pad_sequence(steps, batch_first=True).to(self.device)
        outputs, _ = self.episode(self.step_net(padded))
        last = outputs[torch.arange(len(steps), device=self.device), lengths - 1]
        ids = torch.as_tensor(actions, device=self.device)
        score = torch.as_tensor(rewards, device=self.device, dtype=torch.float32)[:, None]
        return torch.cat([last, self.embedding(ids), score], dim=-1)

    def encode(self, histories):
        z = self.initial(len(histories))
        idx = [i for i, hist in enumerate(histories) if hist]
        if idx:
            lengths = [len(histories[i]) for i in idx]
            episodes = self.summaries([e for i in idx for e in histories[i]])
            episode_seq = pad_sequence(episodes.split(lengths), batch_first=True)
            outputs, _ = self.match(episode_seq)
            z[idx] = outputs[torch.arange(len(idx), device=self.device),
                             torch.tensor(lengths, device=self.device) - 1]
        return z

    def predict(self, z):
        emb = self.embedding.weight
        pairs = torch.cat([z[:, None].expand(-1, len(emb), -1),
                           emb[None].expand(len(z), -1, -1)], dim=-1)
        return self.head(pairs).squeeze(-1)

    def advance(self, z, trajectory, idx, reward):
        event = self.summaries([(trajectory, idx, reward)])
        _, hidden = self.match(event[:, None], z[None])
        return hidden[0]


class ContextModel(nn.ModuleList):
    """Ensemble prediction from an observable history and ordered frozen policy IDs."""
    def __init__(self, members, policy_ids):
        super().__init__(members)
        self.indices = {policy_id: i for i, policy_id in enumerate(policy_ids)}
        if len(self.indices) != len(policy_ids):
            raise ValueError('Duplicate actor ID in the frozen population')

    @torch.no_grad()
    def predict(self, history, policy_ids):
        estimates = [m.predict(m.encode([history]))[0] for m in self]
        mean = torch.stack(estimates).mean(dim=0)
        return mean[[self.indices[name] for name in policy_ids]].cpu().numpy()


def _ensemble(game, actors, cfg):
    hp = cfg['context']
    members = [Predictor(game.feature_dim, len(actors), hp['hidden_dim'], hp['id_dim'])
               for _ in range(hp['ensemble'])]
    return ContextModel(members, [p.policy_id for p in actors]).to(cfg['device'])


def _metrics(y, yhat):
    correct, pred = rankdata(y, axis=1), rankdata(yhat, axis=1)
    correct -= correct.mean(axis=1, keepdims=True)
    pred -= pred.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(correct, axis=1) * np.linalg.norm(pred, axis=1)
    valid = norm > 0
    cors = (correct[valid] * pred[valid]).sum(axis=1) / norm[valid]
    return dict(mse=float(np.mean((y - yhat)**2)), rank_correlation=float(cors.mean()) if len(cors) else None,
                rank_defined=int(valid.sum()),
                decision_regret=float(np.mean(y.max(axis=1) - y[np.arange(len(y)), yhat.argmax(axis=1)])))


@torch.no_grad()
def _evaluate(model, dataset, batch):
    preds = []
    for j in range(0, len(dataset), batch):
        histories = [item[0] for item in dataset[j:j+batch]]
        preds.append(model.predict(model.encode(histories)).cpu().numpy())
    return np.concatenate(preds)


def train_context(game, P, Q, M, opponents_train, opponents_val, cfg, seed, run: Path,
                  behavior_mix=None):
    for attr in ('identity', 'lineage'):
        overlap = {getattr(o, attr) for o in opponents_train} & {getattr(o, attr) for o in opponents_val}
        if overlap:
            raise ValueError(f'Context splits share {attr}: {overlap}')
    hp = cfg['context']
    mix = .5 * nash(M)[0] + .5 / len(P) if behavior_mix is None else behavior_mix
    costs = {'train': {}, 'val': {}}
    train = collect(game, P, opponents_train, mix, cfg, stream(seed, 'context', 'train'), costs['train'])
    val = collect(game, P, opponents_val, mix, cfg, stream(seed, 'context', 'val'), costs['val'])
    started = time.monotonic()
    labels = np.stack([target for _, target in val])
    torch.manual_seed(stream(seed, 'context-init'))
    ensemble = _ensemble(game, P, cfg)
    logs, val_preds = [], []
    for k, model in enumerate(ensemble):
        rng = np.random.default_rng(stream(seed, 'context-order', k))
        opt = torch.optim.Adam(model.parameters(), lr=hp['lr'])
        best = np.inf
        for epoch in range(hp['epochs']):
            order = rng.permutation(len(train))
            model.train()
            total_error = 0.
            for start in range(0, len(order), hp['batch']):
                chunk = [train[i] for i in order[start:start+hp['batch']]]
                histories, targets = zip(*chunk)
                truth = torch.as_tensor(np.stack(targets), device=model.device, dtype=torch.float32)
                loss = nn.functional.mse_loss(model.predict(model.encode(histories)), truth)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_error += loss.item() * len(chunk)
            model.eval()
            preds = _evaluate(model, val, hp['batch'])
            scores = _metrics(labels, preds)
            logs.append(dict(member=k, epoch=epoch+1, train_mse=total_error/len(train), **scores))
            if scores['mse'] < best:
                best = scores['mse']
                best_state = deepcopy(model.state_dict())
                selected = preds
        model.load_state_dict(best_state)
        val_preds.append(selected)
    path = Path(run)
    path.mkdir(parents=True, exist_ok=True)
    json_file(path/'context_metrics.json', dict(training_prefixes=len(train), validation_prefixes=len(val),
              ensemble_validation=_metrics(labels, np.mean(val_preds, axis=0)), epochs=logs,
              dataset_costs=costs, training_seconds=time.monotonic()-started))
    ckpt = dict(actors=[p.policy_id for p in P], state=ensemble.state_dict())
    torch.save(ckpt, path/'context.pt.tmp')
    os.replace(path/'context.pt.tmp', path/'context.pt')
    return ensemble.eval()


def load_context(game, P, cfg, run):
    ckpt = torch.load(Path(run)/'context.pt', map_location=cfg['device'], weights_only=True)
    if ckpt['actors'] != [p.policy_id for p in P]:
        raise ValueError('Context checkpoint was fitted to a different population')
    model = _ensemble(game, P, cfg)
    model.load_state_dict(ckpt['state'])
    return model.eval()


class OnlineAgent:
    """One decision per episode. Carries only observations and settled feedback across episodes."""
    predicted_modes = {'lp', 'argmax', 'no_history', 'random_context', 'interpolation'}

    def __init__(self, P, M, anchor, epsilon, model, mode, rng, *, options=None):
        if mode not in self.predicted_modes | {'exp3', 'nash', 'uniform', 'selfplay'}:
            raise ValueError(f'Unknown deployment mode {mode}')
        if mode in self.predicted_modes and model is None:
            raise ValueError(f'Mode {mode} requires a trained predictor')
        self.M = np.asarray(M, dtype=np.float64)
        self.n = len(P)
        self.x_nash = nash(self.M)[0] if anchor is None else padded_anchor(anchor, self.n)
        self.floor = relative_floor(self.M, self.x_nash, epsilon)
        self.options = None
        if options is not None:
            rows = np.asarray(options, dtype=float)
            if (rows.ndim != 2 or rows.shape[1] != self.n or not len(rows)
                    or not np.isfinite(rows).all() or rows.min() < 0
                    or not np.allclose(rows.sum(axis=1), 1., atol=1e-8, rtol=0)
                    or not np.allclose(rows[0], self.x_nash)
                    or np.min(rows @ self.M - self.floor) < -1e-7):
                raise ValueError("Invalid frozen LP options")
            self.options = rows
        self.mode = mode
        self.model = model
        self.rng = rng
        self.reset()

    def reset(self):
        self.steps = 0
        self.pending = None
        self.errors = []
        self.prediction = None
        self.log_weights = np.zeros(self.n)
        self.z = [m.initial(1) for m in self.model] if self.mode in self.predicted_modes else []

    def _predicted(self):
        vectors = []
        for member, z in zip(self.model, self.z):
            if self.mode == 'random_context':
                z = torch.as_tensor(self.rng.standard_normal(tuple(z.shape)),
                                    device=z.device, dtype=z.dtype)
            vectors.append(member.predict(z)[0])
        self.prediction = torch.stack(vectors).mean(dim=0).cpu().numpy()
        if self.options is not None:
            return self.options[np.argmax(self.options @ self.prediction)]
        if self.mode in ('argmax', 'interpolation'):
            best = np.zeros(self.n)
            best[self.prediction.argmax()] = 1.
            if self.mode == 'argmax':
                return best
            security = self.x_nash @ self.M
            drop = security - best @ self.M
            worse = drop > 0.
            alpha = 1.
            if worse.any():
                alpha = np.clip(((security[worse] - self.floor[worse]) / drop[worse]).min(), 0., 1.)
            return self.x_nash * (1. - alpha) + best * alpha
        try:
            return frontier(self.M, self.prediction, self.floor)[0]
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            self.errors.append(dict(episode=self.steps+1, error=str(exc)))
            return self.x_nash

    @torch.inference_mode()
    def begin_episode(self):
        if self.pending is not None:
            raise RuntimeError('Previous episode has no settled feedback')
        if self.mode == 'uniform':
            x = np.full(self.n, 1. / self.n)
        elif self.mode == 'selfplay':
            x = np.zeros(self.n)
            x[-1] = 1.
        elif self.steps == 0 or self.mode == 'nash':
            x = self.x_nash.copy()
        elif self.mode in self.predicted_modes:
            x = self._predicted()
        elif self.mode == 'exp3':
            weights = np.exp(self.log_weights - self.log_weights.max())
            x = .9 * weights / weights.sum() + .1 / self.n
        idx = int(self.rng.choice(self.n, p=x))
        self.pending = idx, float(x[idx])
        return idx, x

    @torch.inference_mode()
    def end_episode(self, trajectory, reward):
        if self.pending is None:
            raise RuntimeError('No actor was selected for this episode')
        idx, probability = self.pending
        if self.mode in ('lp', 'argmax', 'interpolation'):
            self.z = [m.advance(z, trajectory, idx, reward) for m,z in zip(self.model, self.z)]
        elif self.mode == 'exp3':
            self.log_weights[idx] += .1 / self.n * ((reward + 1.) / 2.) / probability
        self.pending = None
        self.steps += 1
