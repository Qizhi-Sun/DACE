"""History-conditioned deployment of sampled-screened relative PPO options."""
import json
from pathlib import Path

import numpy as np
import torch

from dace.context import OnlineAgent, load_context
from dace.engine import Game, load_policy
from dace.experiment import config


class RelativeAgent(OnlineAgent):
    def __init__(self, run, seed, device='cpu'):
        run = Path(run)
        cfg = config(run / 'config_resolved.yaml')
        cfg['device'] = device
        data = json.loads((run / 'frozen.json').read_text())
        self.actors = [load_policy(run / 'policies' / (name + '.pt')) for name in data['actors']]
        self.n = len(self.actors)
        self.options = np.asarray(data['options'], dtype=float)
        if (self.options.ndim != 2 or self.options.shape[1] != self.n or not len(self.options)
                or np.any(self.options < 0) or not np.allclose(self.options.sum(axis=1), 1.)):
            raise ValueError('Invalid frozen options')
        self.x_nash = self.options[0]
        self.mode = 'lp'  # Reuse OnlineAgent's GRU feedback and episode-level sampling.
        self.model = load_context(Game(cfg['game'], cfg['game_params']), self.actors, cfg, run)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _predicted(self):
        self.prediction = torch.stack([m.predict(z)[0] for m, z in zip(self.model, self.z)]).mean(0).cpu().numpy()
        return self.options[int(np.argmax(self.options @ self.prediction))]
