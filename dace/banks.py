"""Seeded opponents, shared across methods and isolated by training lineage."""
from collections import deque
from pathlib import Path
import json
import os

import numpy as np
import torch
from torch import nn

from dace.experiment import json_file, lock, stream


class ActionPolicy:
    def batch_probs(self, obs, masks):
        return np.stack([self.probs(o, m) for o, m in zip(obs, masks, strict=True)])

    def act(self, obs, mask, rng):
        return int(rng.choice(len(mask), p=self.probs(obs, mask)))


class HeldoutRule(ActionPolicy):
    """A deterministic observation-dependent preference with a seeded tremble."""
    def __init__(self, game, name, seed):
        self.policy_id = name
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(size=(game.obs_dim, game.n_actions))
        self.bias = rng.normal(size=game.n_actions)
        self.tremble = rng.uniform(.02, .25)

    def probs(self, obs, mask):
        legal = np.asarray(mask, bool)
        x = np.where(legal, obs @ self.weights + self.bias, -np.inf)
        p = self.tremble * legal / legal.sum()
        p[np.argmax(x)] += 1 - self.tremble
        return p


class QPolicy(ActionPolicy):
    def __init__(self, game, name, device):
        self.policy_id = name
        self.net = nn.Sequential(nn.Linear(game.obs_dim, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, game.n_actions)).to(device)
        self.device = device

    def batch_probs(self, obs, mask):
        with torch.inference_mode():
            values = self.net(torch.as_tensor(obs, dtype=torch.float32, device=self.device)).cpu().numpy()
        legal = np.asarray(mask, dtype=bool)
        p = .02 * legal / legal.sum(axis=-1, keepdims=True)
        best = np.argmax(np.where(legal, values, -np.inf), axis=-1)
        p[np.arange(len(best)), best] += .98
        return p

    def probs(self, obs, mask):
        return self.batch_probs(np.asarray(obs)[None],np.asarray(mask)[None])[0]


def dqn(game, name, opponents, steps, seed, device, path):
    from dace.engine import play
    torch.manual_seed(seed)
    q = QPolicy(game, name, device)
    if path.exists():
        q.net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return q
    target = QPolicy(game, name, device)
    target.net.load_state_dict(q.net.state_dict())
    opt = torch.optim.Adam(q.net.parameters(), lr=3e-4)
    rng = np.random.default_rng(seed)
    memory = deque(maxlen=50000)
    seen = 0
    updates = 0
    episode = []

    class Collector:
        policy_id = name

        def act(self, obs, mask, action_rng):
            explore = max(.05, 1 - (seen + len(episode)) / max(1, .7 * steps))
            a = (int(action_rng.choice(np.flatnonzero(mask))) if action_rng.random() < explore
                 else q.act(obs, mask, action_rng))
            episode.append((obs.copy(), np.asarray(mask, bool).copy(), a))
            return a

    collector = Collector()
    while seen < steps:
        episode.clear()
        _, reward = play(game, opponents[int(rng.integers(len(opponents)))], collector,
                         int(rng.integers(2**32)))
        for index, (obs, _, action) in enumerate(episode):
            terminal = index + 1 == len(episode)
            nxt, mask, _ = episode[index if terminal else index + 1]
            memory.append((obs, action, -reward if terminal else 0., nxt, mask, terminal))
            seen += 1
            if len(memory) >= min(32, steps) and seen % 4 == 0:
                batch = [memory[i] for i in rng.choice(len(memory), min(64, len(memory)), replace=False)]
                s, a, r, ns, lm, end = [torch.as_tensor(np.asarray(z), device=device) for z in zip(*batch)]
                v = q.net(s.float()).gather(1, a[:, None]).squeeze(1)
                with torch.no_grad():
                    future = target.net(ns.float()).masked_fill(~lm, -torch.inf).amax(1)
                    y = r.float() + torch.where(end, 0., future)
                opt.zero_grad()
                nn.functional.smooth_l1_loss(v, y).backward()
                opt.step()
                updates += 1
                if updates % 100 == 0:
                    target.net.load_state_dict(q.net.state_dict())
            if seen >= steps:
                break
    torch.save(q.net.state_dict(), path.with_suffix('.tmp'))
    os.replace(path.with_suffix('.tmp'), path)
    return q


class TabularPolicy(ActionPolicy):
    def __init__(self, name, table):
        self.policy_id = name
        self.table = table

    def probs(self, obs, mask):
        return self.table[np.asarray(obs, np.float32).tobytes()]


def cfr(game, name, iterations, seed, path):
    if not path.exists():
        from open_spiel.python.algorithms import outcome_sampling_mccfr
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            solver = outcome_sampling_mccfr.OutcomeSamplingSolver(game.game)
            for _ in range(iterations):
                solver.iteration()
            policy = solver.average_policy()
            table = {}
            def visit(node):
                if node.is_terminal():
                    return
                if node.current_player() == 1:
                    obs, _ = game.inputs(node, 1)
                    key = np.asarray(obs, np.float32).tobytes()
                    if key not in table:
                        p = np.zeros(game.n_actions)
                        for a, prob in policy.action_probabilities(node, 1).items():
                            p[a] = prob
                        table[key] = p
                for action in node.legal_actions():
                    visit(node.child(action))
            visit(game.game.new_initial_state())
        finally:
            np.random.set_state(state)
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, obs=np.stack([np.frombuffer(k, dtype=np.float32) for k in table]),
                 probs=np.stack(list(table.values())))
        os.replace(tmp, path)
    with np.load(path, allow_pickle=False) as data:
        return TabularPolicy(name, {o.tobytes(): p for o,p in zip(data['obs'], data['probs'])})


def build_bank(game, cfg, seed, split):
    from dace.engine import uniform_policy, rule_policy, load_policy, save_policy
    from dace.ppo import train_br
    from dace.opponents import fixed, switching
    import hashlib
    params = (str(game.game), cfg['bank_instances'], cfg['bank_ppo_steps'], cfg['bank_dqn_steps'],
              cfg['bank_cfr_iterations'], cfg['ppo'], cfg['device'])
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    folder = Path(cfg['output_root']) / cfg['label'] / '_banks' / str(seed) / digest / split
    folder.mkdir(parents=True, exist_ok=True)
    templates, policies = [], []
    with lock(folder / '.lock'):
        if split == 'target':
            p = uniform_policy(game, 'target-uniform')
            policies.append(p)
            templates.append(fixed(p, p.policy_id, p.policy_id, 'uniform'))
        for i in range(cfg['bank_instances']):
            local = stream(seed, 'bank', split, i)
            group = f'{split}-{local}'
            make_rule = HeldoutRule if split == 'test' else rule_policy
            rule = make_rule(game, group + '-rule', local)
            opponents = [rule_policy(game, group + f'-sparring-{j}', stream(local,j)) for j in range(3)]
            name = group + '-ppo'
            path = folder / (name + '.pt')
            if path.exists():
                learned = load_policy(path)
            else:
                budget = max(1, int(cfg['bank_ppo_steps'] * (.25, .5, 1.)[i % 3]))
                learned, stats = train_br(game, opponents, np.full(3, 1/3), 1, budget, local, cfg, name)
                tmp = path.with_suffix('.tmp')
                save_policy(learned, tmp)
                os.replace(tmp, path)
                json_file(folder / (name + '.json'), {k:float(v) for k,v in stats.items()
                                                       if isinstance(v,(int,float,np.number))})
            pool = [(rule, 'heldout_rule' if split == 'test' else 'biased_rule'), (learned, 'ppo')]
            if split == 'test':
                q = dqn(game, group + '-dqn', opponents, cfg['bank_dqn_steps'], stream(local,'dqn'),
                        cfg['device'], folder / (group + '-dqn.pt'))
                pool.append((q, 'dqn'))
                if game.name in ('kuhn_poker','leduc_poker'):
                    table = cfr(game, group + '-mccfr', cfg['bank_cfr_iterations'], stream(local,'cfr'),
                                folder / (group + '-mccfr.npz'))
                    pool.append((table,'mccfr'))
            for p,family in pool:
                policies.append(p)
                templates.append(fixed(p, p.policy_id, group, family))
            if split in ('train','val','test'):
                for kind in ('fixed_switch','hazard','adaptive'):
                    templates.append(switching(rule, learned, group + '-' + kind, group, kind))
    return templates, policies
