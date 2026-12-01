"""Train a responding player against the complete frozen, history-dependent match."""
import math
import os
import time

import numpy as np
import torch
from torch import nn

from dace.experiment import stream
from dace.engine import play


class AuditPolicy:
    """B observes its own decisions and settled rewards across hands."""
    policy_id = 'match-response'

    def __init__(self, network, game, horizon, device):
        self.net = network
        self.device = device
        self.actions = np.zeros(game.n_actions, np.float32)
        self.last_obs = np.zeros(game.obs_dim, np.float32)
        self.last_reward = self.sum_reward = 0.
        self.horizon = horizon
        self.episode = 0
        self.records = []

    def act(self, obs, mask, rng):
        memory = [self.episode / self.horizon, self.last_reward, self.sum_reward / self.horizon]
        state = np.concatenate((obs, self.last_obs, self.actions/max(1,self.actions.sum()), memory)).astype(np.float32)
        with torch.no_grad():
            logits, value = self.net(torch.as_tensor(state, device=self.device))
            distribution = torch.distributions.Categorical(logits=logits.masked_fill(
                ~torch.as_tensor(mask, dtype=torch.bool, device=self.device), -torch.inf))
            probs = distribution.probs.cpu().numpy().astype(float)
        a = int(rng.choice(len(mask), p=probs/probs.sum()))
        self.records.append((state, np.asarray(mask,bool).copy(), a, float(np.log(probs[a])), value.item()))
        self.last_obs[:] = obs
        self.actions[a] += 1
        return a

    def settle(self, a_reward):
        self.last_reward = -a_reward
        self.sum_reward -= a_reward
        self.episode += 1


class AuditNet(nn.Module):
    def __init__(self, game):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2*game.obs_dim + game.n_actions + 3,128),
                                  nn.ReLU(),nn.Linear(128,128),nn.ReLU())
        self.actor = nn.Linear(128,game.n_actions)
        self.value = nn.Linear(128,1)

    def forward(self,x):
        hidden = self.body(x)
        return self.actor(hidden), self.value(hidden).squeeze(-1)


def match(game, P, agent_factory, network, horizon, device, seed):
    b = AuditPolicy(network,game,horizon,device)
    a = agent_factory(stream(seed,'a'))
    rewards = []
    immediate = []
    # Chance can end an episode without a B decision. Assign its reward to
    # the preceding decision in this match, if one exists.
    for e in range(horizon):
        i,_ = a.begin_episode()
        start = len(b.records)
        trajectory,reward = play(game,P[i],b,stream(seed,'hand',e))
        a.end_episode(trajectory,reward)
        b.settle(reward)
        rewards.append(reward)
        immediate.extend([0.]*(len(b.records)-start))
        if immediate:
            immediate[-1] -= reward
    return b.records, np.cumsum(immediate[::-1])[::-1].copy(), np.mean(rewards)


def train_response(game,P,factory,horizon,cfg,seed,path):
    device = cfg['device']
    torch.manual_seed(seed)
    net = AuditNet(game).to(device)
    if path.exists():
        saved = torch.load(path,map_location=device,weights_only=True)
        net.load_state_dict(saved['state'])
        return net, saved['steps'], saved['seconds']
    started = time.monotonic()
    opt = torch.optim.Adam(net.parameters(),lr=3e-4)
    steps = index = 0
    rng = np.random.default_rng(seed)
    budget = cfg['audit_steps']
    while steps < budget:
        samples, returns = [], []
        goal = min(cfg['ppo']['rollout'],budget-steps)
        while len(samples) < goal:
            records,gains,_ = match(game,P,factory,net,horizon,device,stream(seed,'train',index))
            index += 1
            samples.extend(records)
            returns.extend(gains)
        s,m,a,logp,v = [torch.as_tensor(np.asarray(z),device=device) for z in zip(*samples)]
        rt = torch.tensor(returns,dtype=torch.float32,device=device)
        adv = rt-v.float()
        adv = (adv-adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        for _ in range(cfg['ppo']['epochs']):
            for ids in np.array_split(rng.permutation(len(samples)),
                                      math.ceil(len(samples)/cfg['ppo']['minibatch'])):
                logits,values = net(s[ids])
                dist = torch.distributions.Categorical(logits=logits.masked_fill(~m[ids],-torch.inf))
                ratio = (dist.log_prob(a[ids])-logp[ids].float()).exp()
                surrogate = torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids])
                loss = -surrogate.mean() + .5*(values-rt[ids]).square().mean() - .01*dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),.5)
                opt.step()
        steps += len(samples)
    seconds = time.monotonic()-started
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save({'state':net.state_dict(),'steps':steps,'seconds':seconds},tmp)
    os.replace(tmp,path)
    return net,steps,seconds


def audit(game,P,factory,horizon,cfg,seed,run,tag):
    models,rows = [],[]
    n = math.ceil(cfg['audit_eval_episodes']/horizon)
    for k in range(cfg['audit_seeds']):
        net,steps,seconds = train_response(game,P,factory,horizon,cfg,stream(seed,'audit-training',tag,k),
                                           run/'audit_checkpoints'/tag/f'{k}.pt')
        def score(network, phase):
            return np.mean([match(game,P,factory,network,horizon,cfg['device'],stream(seed,'audit-assess',phase,i))[2]
                            for i in range(n)])
        value = score(net,'selection')
        models.append(net)
        rows.append(dict(audit_seed=k, selection_return=float(value),steps=steps,training_seconds=seconds,
                         eval_episodes=n*horizon))
    best = int(np.argmin([r['selection_return'] for r in rows]))
    for k,row in enumerate(rows):
        row['selected'] = k == best
        row['heldout_return'] = float(score(models[k],'report')) if k == best else np.nan
    return rows
