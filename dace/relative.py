"""Offline PPO against losses relative to a frozen warm-start mixture."""
import json
from datetime import datetime

import numpy as np

from dace.engine import load_policy, save_policy, uniform_policy
from dace.experiment import json_file, stream
from dace.lp import nash
from dace.ppo import _train, train_br
from dace.sampled_poker import PokerSampler


def progress(stage, **fields):
    print(datetime.now().isoformat(timespec='seconds'), stage, json.dumps(fields), flush=True)


def dual_update(lam, drops, sigma, rate):
    return np.maximum(0., lam + rate * (np.asarray(drops) - sigma))


def max_share(upper, sigma):
    return 1. if upper <= sigma else sigma / upper


def schedule(seed, n, block):
    return int(np.random.default_rng(stream(seed, 'cycle', block // n)).permutation(n)[block % n])


def option_matrix(anchor, shares):
    """Only these rows (not their individual components) are eligible to play."""
    rows = np.zeros((len(shares) + 1, len(anchor) + len(shares)))
    rows[0, :len(anchor)] = anchor
    for i, alpha in enumerate(shares):
        rows[i+1, :len(anchor)] = (1 - alpha) * np.asarray(anchor)
        rows[i+1, len(anchor)+i] = alpha
    return rows


def train_rival(game, base, anchor, candidate, cfg, seed, name):
    # A-hidden: B sees the identical observation interface in both branches.
    # E[signed B reward] = (u(anchor,B) - u(candidate,B)) / 2.
    return _train(game, base + [candidate], np.r_[.5 * anchor, .5], 1,
                  cfg['relative']['search_steps'], seed, cfg, name, None,
                  reward_signs=[-1.] * len(base) + [1.])


class Expansion:
    def __init__(self, sampler, base, anchor, risks, target, cfg, seed, block):
        self.sim, self.base, self.anchor = sampler, base, anchor
        self.risks, self.target, self.cfg = risks, target, cfg
        self.hp = cfg['relative']
        self.block = block
        self.seed = stream(seed, 'expand', block)
        self.lam = np.zeros(len(risks))
        self.trace, self.searches = [], []
        self.next_step = min(self.hp['dual_every'], cfg['br_steps'])
        self.repaired = False

    def assess(self, candidate, rivals, tag, episodes):
        rows = []
        for rival in rivals:
            key = stream(self.seed, tag, rival.policy_id)
            ref = self.sim.draw(self.base, self.anchor, rival, key, episodes)
            alt = self.sim.draw([candidate], [1.], rival, key, episodes)
            diff = ref - alt
            rows.append([ref.mean(), alt.mean(), diff.mean(), diff.std(ddof=1)/np.sqrt(episodes)])
        return np.array(rows)

    def search(self, candidate, phase, restarts):
        rivals = []
        for k in range(restarts):
            name = f'risk.{self.block}.{phase}.{k}'
            progress('risk_search', block=self.block, phase=phase, restart=k)
            b, stats = train_rival(self.sim.game, self.base, self.anchor, candidate,
                                   self.cfg, stream(self.seed, name), name)
            rivals.append(b)
            self.searches.append(dict(id=name, stats=stats))
        scores = self.assess(candidate, rivals, ('selection', phase), self.hp['selection_episodes'])
        for record, score in zip(self.searches[-restarts:], scores):
            record['selection'] = score.tolist()
        self.risks.append(rivals[int(np.argmax(scores[:, 2]))])
        self.lam = np.r_[self.lam, 0.]

    def distribution(self):
        w = np.r_[1., self.lam]
        return [self.target] + self.risks, w / w.sum()

    def update(self, candidate, step):
        # Search during optimization, then keep the same network and Adam moments.
        if not self.repaired and step >= self.cfg['br_steps']:
            self.search(candidate, 'repair', 1)
            self.repaired = True
        hp = self.hp
        drops = self.assess(candidate, self.risks, ('dual', step), hp['dual_episodes'])[:, 2]
        self.lam = dual_update(self.lam, drops, hp['sigma'], hp['dual_lr'])
        self.trace.append(dict(step=step, drops=drops.tolist(), lam=self.lam.tolist()))
        self.next_step = step + hp['dual_every']
        if not self.repaired:
            self.next_step = min(self.next_step, self.cfg['br_steps'])
        return self.distribution()

    def train(self):
        opponents, probs = self.distribution()
        hp = self.hp
        candidate, stats = _train(self.sim.game, opponents, probs, 0,
                                  self.cfg['br_steps'] + hp['repair_steps'], self.seed,
                                  self.cfg, f'candidate.{self.block}', None, controller=self)
        self.search(candidate, 'final', hp['search_restarts'])
        estimates = self.assess(candidate, self.risks, 'calibration', hp['selection_episodes'])
        bound = self.bound(estimates)
        # Precommit an optional baseline mixture on the calibration split only.
        share = max_share(bound, hp['sigma'])
        if share < 1.:
            share *= .9
        checked = self.assess(candidate, self.risks, 'admission', hp['audit_episodes'])
        limit = self.bound(checked)
        accepted = share >= hp['min_share'] and share * limit <= hp['sigma']
        result = dict(block=self.block, target=self.target.policy_id, actor=candidate.policy_id,
                      stats=stats, dual=self.trace, searches=self.searches,
                      risks=[p.policy_id for p in self.risks], calibration=estimates.tolist(),
                      admission=checked.tolist(), share=share, accepted=bool(accepted),
                      raw_pass=bool(limit <= hp['sigma']), worst_adjusted_drop=limit)
        return candidate, result

    def bound(self, rows):
        # Empirical screening margin, not a simultaneous confidence certificate.
        return float(np.max(rows[:, 2] + self.hp['margin_se'] * rows[:, 3]))


class Population:
    def __init__(self, game, cfg, seed, run, targets):
        self.game, self.cfg, self.seed, self.run, self.targets = game, cfg, seed, run, targets
        self.sim = PokerSampler(game)
        self.folder = run / 'policies'
        self.path = run / 'population.json'
        if self.path.exists():
            state = json.loads(self.path.read_text())
            self.base, self.risks = self.load(state['base']), self.load(state['risks'])
            self.M = np.asarray(state['warm_M'])
            self.blocks = state['blocks']
            if state['targets'] != [p.policy_id for p in targets]:
                raise ValueError('Training targets changed')
        else:
            self.base = [uniform_policy(game, 'warm.a0')]
            self.risks = [uniform_policy(game, 'warm.b0')]
            self.M = np.empty((0, 0))
            self.blocks = []
            self.refresh()
            self.commit(self.base + self.risks)

    def load(self, names):
        return [load_policy(self.folder / (name + '.pt')) for name in names]

    def commit(self, new):
        for policy in new:
            save_policy(policy, self.folder / (policy.policy_id + '.pt'))
        json_file(self.path, dict(base=[p.policy_id for p in self.base],
                                  risks=[p.policy_id for p in self.risks],
                                  targets=[p.policy_id for p in self.targets],
                                  warm_M=self.M.tolist(), anchor=nash(self.M)[0].tolist(),
                                  blocks=self.blocks, warm_rounds=len(self.base)-1,
                                  completed_blocks=len(self.blocks)))

    def refresh(self):
        old = self.M
        self.M = np.empty((len(self.base), len(self.risks)))
        for i, a in enumerate(self.base):
            for j, b in enumerate(self.risks):
                self.M[i, j] = (old[i, j] if i < len(old) and j < len(old) else
                                self.sim.draw([a], [1.], b, stream(self.seed, 'warm_M', i, j),
                                              self.cfg['payoff_eval_episodes']).mean())

    def train(self):
        for k in range(len(self.base), self.cfg['warmstart_br_rounds'] + 1):
            x, y, _ = nash(self.M)
            new = []
            for seat, pool, weights in [(0, self.risks, y), (1, self.base, x)]:
                progress('warm', round=k, seat=seat)
                p, stats = train_br(self.game, pool, weights, seat, self.cfg['br_steps'],
                                    stream(self.seed, 'population', 'warm_' + 'ab'[seat], k-1, seat),
                                    self.cfg, f'warm.{"ab"[seat]}{k}')
                new.append(p)
                json_file(self.run / 'warm' / (p.policy_id + '.json'), stats)
            self.base.append(new[0])
            self.risks.append(new[1])
            self.refresh()
            self.commit(new)
        self.anchor = nash(self.M)[0]
        for k in range(len(self.blocks), self.cfg['expansion_blocks']):
            target = self.targets[schedule(self.seed, len(self.targets), k)]
            progress('adaptive', block=k, target=target.policy_id, risks=len(self.risks))
            start = len(self.risks)
            before = self.sim.episodes
            exp = Expansion(self.sim, self.base, self.anchor, self.risks, target, self.cfg, self.seed, k)
            actor, row = exp.train()
            row['sampled_evaluation_hands'] = self.sim.episodes - before
            json_file(self.run / 'blocks' / f'{k:04}.json', row)
            summary = {key:row[key] for key in ('block','target','actor','accepted','share','raw_pass',
                                                 'worst_adjusted_drop')}
            self.blocks.append(summary)
            self.commit([actor] + self.risks[start:])
            progress('committed', **summary)

    def freeze(self):
        # Audit each admitted option against ALL later columns on a new seed stream.
        hp = self.cfg['relative']
        kept, shares, report = [], [], []
        for row in self.blocks:
            if not row['accepted']:
                continue
            actor, = self.load([row['actor']])
            exp = Expansion(self.sim, self.base, self.anchor, self.risks, None, self.cfg,
                            self.seed, row['block'])
            audit = exp.assess(actor, self.risks, 'freeze', hp['audit_episodes'])
            limit = exp.bound(audit) * row['share']
            ok = bool(limit <= hp['sigma'])
            report.append(dict(actor=actor.policy_id, share=row['share'], checks=audit.tolist(),
                               worst_adjusted_drop=limit, passed=ok))
            if ok:
                kept.append(actor)
                shares.append(row['share'])
        actors = self.base + kept
        options = option_matrix(self.anchor, shares)
        tables = {}
        for tag, rivals in [('M', self.risks), ('R', self.targets)]:
            raw = np.array([[self.sim.draw([a], [1.], b, stream(self.seed, 'report', tag, i, j),
                                          self.cfg['payoff_eval_episodes']).mean()
                             for j, b in enumerate(rivals)] for i, a in enumerate(actors)])
            tables[tag] = (options @ raw).tolist()
        json_file(self.run / 'frozen.json', dict(actors=[p.policy_id for p in actors],
                  options=options.tolist(), audit=report, **tables))
        progress('frozen', options=len(options), risks=len(self.risks))
        return actors, options
