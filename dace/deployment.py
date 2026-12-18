"""Match-local decisions. The online LP receives only frozen M, p0 and predicted returns."""
from copy import copy
from pathlib import Path

import numpy as np
import torch

from dace.experiment import DEPLOYMENT_MODES
from dace.lp import nash, padded_anchor, relative_floor, solve_frontier


LP_MODES = frozenset({'lp', 'no_history', 'random_context'})
PREDICTED_MODES = LP_MODES | {'argmax', 'interpolation'}


def deployment_modes(method):
    return DEPLOYMENT_MODES[method]


def needs_context(method):
    return not PREDICTED_MODES.isdisjoint(deployment_modes(method))


def combinations(cfg):
    for mode in deployment_modes(cfg['method']):
        budgets = cfg['risk_grid'] if mode in LP_MODES or mode == 'interpolation' else [0.]
        for eps in budgets:
            for horizon in cfg['match_horizon']:
                yield mode, eps, horizon


class EpisodeAgent:
    """Draw once per hand. Consume only the settled feedback for that hand."""

    def reset(self):
        self.steps = 0
        self.pending = self.prediction = self.last_lp = None
        self.errors = []
        self.log_weights = np.zeros(self.n)
        self.z = [m.initial(1) for m in self.model] if self.model is not None else []

    def new_match(self, seed):
        agent = copy(self)
        agent.rng = np.random.default_rng(seed)
        agent.reset()
        return agent

    def _mixture(self):
        raise NotImplementedError

    @torch.inference_mode()
    def begin_episode(self):
        if self.pending is not None:
            raise RuntimeError('Previous episode has no settled feedback')
        self.last_lp = None
        x = self._mixture()
        idx = int(self.rng.choice(self.n, p=x))
        self.pending = idx, float(x[idx])
        return idx, x

    @torch.inference_mode()
    def end_episode(self, trajectory, reward):
        if self.pending is None:
            raise RuntimeError('No actor was selected for this episode')
        idx, probability = self.pending
        if self.model is not None and self.mode not in ('no_history', 'random_context'):
            self.z = [m.advance(z, trajectory, idx, reward)
                      for m, z in zip(self.model, self.z, strict=True)]
        elif self.mode == 'exp3':
            self.log_weights[idx] += .1 / self.n * ((reward + 1.) / 2.) / probability
        self.pending = None
        self.steps += 1

    def predict(self):
        vectors = []
        for member, z in zip(self.model, self.z, strict=True):
            if self.mode == 'random_context':
                z = torch.as_tensor(self.rng.standard_normal(tuple(z.shape)), device=z.device, dtype=z.dtype)
            vectors.append(member.predict(z)[0])
        self.prediction = torch.stack(vectors).mean(dim=0).cpu().numpy()
        return self.prediction


class OnlineAgent(EpisodeAgent):
    """Optimize a fresh distribution over all actors after each observed episode."""

    def __init__(self, actors, M, anchor, epsilon, model, mode, rng):
        if mode not in PREDICTED_MODES | {'exp3', 'nash', 'uniform', 'selfplay'}:
            raise ValueError(f'Unknown deployment mode {mode}')
        if mode in PREDICTED_MODES and model is None:
            raise ValueError(f'Mode {mode} requires a trained predictor')
        self.actors = tuple(actors)
        self.n = len(actors)
        self.M = np.array(M, dtype=np.float64, copy=True)
        if self.M.ndim != 2 or self.M.shape[0] != self.n:
            raise ValueError('Expected one risk matrix row per actor')
        self.anchor = nash(self.M)[0] if anchor is None else padded_anchor(anchor, self.n)
        self.floor = relative_floor(self.M, self.anchor, epsilon)
        for array in (self.M, self.anchor, self.floor):
            array.setflags(write=False)
        self.mode, self.rng = mode, rng
        self.model = model if mode in PREDICTED_MODES else None
        self.reset()

    def _mixture(self):
        if self.mode == 'uniform':
            return np.full(self.n, 1. / self.n)
        if self.mode == 'selfplay':
            return self._one_hot(-1)
        if self.mode == 'nash' or (self.steps == 0 and self.mode != 'no_history'):
            return self.anchor.copy()
        if self.mode == 'exp3':
            weights = np.exp(self.log_weights - self.log_weights.max())
            return .9 * weights / weights.sum() + .1 / self.n
        c = self.predict()
        if self.mode in LP_MODES:
            try:
                solution = solve_frontier(self.M, c, self.floor)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                error = dict(episode=self.steps + 1, error=str(exc))
                self.errors.append(error)
                self.last_lp = error
                return self.anchor.copy()
            self.last_lp = dict(value=solution.value, **solution.diagnostics)
            return solution.x
        return self._greedy_baseline(c)

    def _one_hot(self, index):
        x = np.zeros(self.n)
        x[index] = 1.
        return x

    def _greedy_baseline(self, c):
        best = self._one_hot(c.argmax())
        if self.mode == 'argmax':
            return best
        security = self.anchor @ self.M
        drop = security - best @ self.M
        worse = drop > 0.
        alpha = 1.
        if worse.any():
            alpha = np.clip(((security[worse] - self.floor[worse]) / drop[worse]).min(), 0., 1.)
        return self.anchor * (1. - alpha) + best * alpha


def agent_factory(actors, matrix, snapshot, model, mode, epsilon, *, method='dace'):
    """Share only frozen inputs. A new RNG and history are created for every match."""
    if 'screening' in snapshot:
        raise ValueError('A frozen candidate library cannot be used as an online LP run')
    key = 'x_ne' if mode == 'nash' and method in ('nash', 'nash_standard') else 'anchor'
    agent = OnlineAgent(actors, matrix, snapshot[key], epsilon, model, mode, np.random.default_rng(0))
    return agent.new_match


def load_online_agent(run, seed, *, epsilon=None, device='cpu'):
    """Deploy from disk without loading target rewards, risk opponents or evaluation data."""
    from dace.checkpoints import deployment_inputs
    from dace.context import load_context
    from dace.engine import Game
    from dace.experiment import config, require_final

    run = Path(run)
    cfg = config(run / 'config_resolved.yaml')
    if epsilon is None:
        if len(cfg['risk_grid']) != 1:
            raise ValueError('Specify epsilon when the run has multiple risk budgets')
        epsilon = cfg['risk_grid'][0]
    snapshot = require_final(run, cfg)
    actors, M = deployment_inputs(run, snapshot)
    game = Game(cfg['game'], cfg['game_params'])
    model = load_context(game, actors, dict(cfg, device=device), run)
    return agent_factory(actors, M, snapshot, model, 'lp', epsilon)(seed)
