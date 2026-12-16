"""Paired Leduc ablation. Read only warm-start policies and the old target bank."""
import argparse
import json
from pathlib import Path
import traceback

import numpy as np
from open_spiel.python.algorithms import sequence_form_utils as seq
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
import torch

from dace.controlled import BettingRule, STYLES, frozen_seat
from dace.engine import Game, load_policy, save_policy
from dace.experiment import config, json_file, lock, locked_config
from dace.offline_candidates import file_hash
from dace.relative import Expansion, progress, schedule
from dace.sampled_poker import PokerSampler
from scripts.ablate_relative import target
from scripts.evaluate_relative import ROOT, load, read
from scripts.train_candidates import actor_sequences


ARMS = ('target', 'fixed', 'dual')
DEFAULT = 'configs/leduc_dual_ablation.yaml'


class FixedBank(Expansion):
    """Run the same measurements in every arm. Only dual uses them to select opponents."""

    def __init__(self, *args, arm):
        super().__init__(*args)
        if arm not in ARMS or not self.risks:
            raise ValueError('Unknown treatment or empty risk bank')
        self.arm = arm

    def search(self, candidate, phase, restarts):
        # Disable both repair and post-training searches. Never change Q.
        return

    def distribution(self):
        if self.arm == 'dual':
            return super().distribution()
        # Common first rollout period, then a fixed allocation or target alone.
        mass = self.cfg['fixed_risk_mass'] if self.trace and self.arm == 'fixed' else 0.
        return [self.target] + self.risks, np.r_[1.-mass, np.full(len(self.risks), mass/len(self.risks))]

    def update(self, candidate, step):
        opponents, weights = super().update(candidate, step)
        self.trace[-1]['used_probabilities'] = weights.tolist()
        return opponents, weights


def inputs(game, cfg, seed):
    p = read(seed, 'population')
    n = cfg['warmstart_br_rounds'] + 1
    names = p['base'] + p['risks'][:n]
    if (names != [f'warm.{role}{i}' for role in 'ab' for i in range(n)]
            or len(p['targets']) != 17 or len(set(p['targets'])) != 17):
        raise ValueError('Unexpected warm start or target bank')
    policies = load(seed, names)
    targets = [target(game, seed, name) for name in p['targets']]
    if [a.policy_id for a in policies + targets] != names + p['targets']:
        raise ValueError('Policy ID mismatch')
    for k in range(cfg['expansion_blocks']):
        if p['blocks'][k]['target'] != p['targets'][schedule(seed, len(targets), k)]:
            raise ValueError('Target order mismatch')
    anchor = np.array(p['anchor'])
    np.testing.assert_allclose(anchor.sum(), 1.)
    return policies[:n], anchor, policies[n:], targets


class Audit:
    """Exact calculations downstream of all training and sampled decisions."""

    def __init__(self, game, base, anchor, risks, targets):
        self.game = game
        self.tests = [frozen_seat(game, BettingRule(game, s), 1, s) for s in STYLES]
        self.tests += targets + risks
        self.n_risks = len(risks)
        _, ids, act, parents, payoff, _ = seq.construct_vars(game.game)
        flow = seq.construct_constraint_vars(parents, ids, act)
        self.spec = (ids[0], act[0], parents[0], flow[0])
        self.F, self.rhs = csr_matrix(flow[1][0]), flow[1][1]
        self.payoff = csr_matrix(payoff[0]).T / game.scale
        self.ref = self.vectors(base) @ anchor
        self.w0 = self.minimum(self.ref)
        self.baseline = anchor @ np.array([self.returns(a) for a in base])

    def vectors(self, policies):
        return self.payoff @ actor_sequences(self.game, 0, policies, *self.spec)

    def minimum(self, c):
        r = linprog(c, A_eq=self.F, b_eq=self.rhs, bounds=(0, None), method='highs',
                    options=dict(dual_feasibility_tolerance=1e-10, primal_feasibility_tolerance=1e-10))
        if not r.success:
            raise ArithmeticError(r.message)
        return r.fun

    def returns(self, actor):
        return np.array([self.game.exact_tree.evaluate(actor, b)[0] for b in self.tests])

    def score(self, actor, share, target_index):
        c = self.vectors([actor])[:, 0]
        gain = self.returns(actor) - self.baseline
        risk = self.w0 - self.minimum(c)
        mix = self.w0 - self.minimum((1-share)*self.ref + share*c)
        full = -self.minimum(c - self.ref)
        pool = -gain[-self.n_risks:].min()
        if max(pool, risk) > full + 1e-7 or mix > share*risk + 1e-7:
            raise ArithmeticError('Inconsistent exact risk calculation')
        return dict(w0=self.w0, raw_risk=risk, mix_risk=mix, raw_pool_loss=pool,
                    raw_full_loss=full, raw_gain=gain[:4].mean(), raw_three=gain[:3].mean(),
                    raw_target=gain[4+target_index], target_gains=gain[4:-self.n_risks].tolist(),
                    **{'raw_'+s: x for s, x in zip(STYLES, gain[:4])})


def run_one(cfg, seed, block, arm, folder, sim, data, audit):
    base, anchor, risks, targets = data
    i = schedule(seed, len(targets), block)
    path = folder / str(seed) / arm / f'{block:04d}.json'
    model = path.with_suffix('.pt')
    if path.exists():
        row = json.loads(path.read_text())
        if (row['arm'], row['seed'], row['block'], row['target'], row['sha256']) != (
                arm, seed, block, targets[i].policy_id, file_hash(model)):
            raise ValueError(f'Inconsistent checkpoint {path}')
        return row
    progress('start', seed=seed, block=block, arm=arm, target=targets[i].policy_id)
    exp = FixedBank(sim, base, anchor, risks.copy(), targets[i], cfg, seed, block, arm=arm)
    start = sim.episodes
    actor, row = exp.train()
    hp = cfg['relative']
    freeze = exp.assess(actor, risks, 'freeze', hp['audit_episodes'])
    row.update(seed=seed, arm=arm, train_seed=exp.seed, freeze=freeze.tolist(),
               kept=bool(row['accepted'] and row['share']*exp.bound(freeze) <= hp['sigma']),
               sampled_hands=sim.episodes-start)
    stats = row['stats']
    if (stats['actual_steps'] != cfg['br_steps'] + hp['repair_steps'] or row['searches']
            or (arm == 'target' and sum(stats['opponent_counts'][1:]))):
        raise ArithmeticError('Invalid training budget or opponent exposure')
    row.update(audit.score(actor, row['share'], i))
    save_policy(actor, model)
    row['sha256'] = file_hash(model)
    json_file(path, row)
    progress('saved', seed=seed, block=block, arm=arm, seconds=stats['elapsed_seconds'],
             steps=stats['actual_steps'], hands=row['sampled_hands'])
    return row


def experiment(cfg):
    folder = Path(cfg['output_root'])
    with lock(folder / '.run.lock'):
        locked_config(folder, cfg)
        torch.set_num_threads(cfg['torch_threads'])
        if not 0 < cfg['fixed_risk_mass'] < 1:
            raise ValueError('Invalid fixed allocation')
        game = Game(cfg['game'], cfg['game_params'])
        sim = PokerSampler(game)
        seeds = cfg['seeds']
        datasets = {s: inputs(game, cfg, s) for s in seeds}
        for seed, (base, anchor, risks, targets) in datasets.items():
            # Fingerprint the actual inputs, including regenerated rule policies.
            from hashlib import sha256
            identity = dict(anchor=anchor.tolist(), policies={
                p.policy_id: sha256(b''.join(p.weights[k].tobytes() for k in sorted(p.weights))).hexdigest()
                for p in base + risks + targets})
            locked_config(folder / str(seed), identity)
        audits = {}
        total = len(seeds) * cfg['expansion_blocks']
        count = 0
        for k in range(cfg['expansion_blocks']):
            for seed in seeds:
                if seed not in audits:
                    audits[seed] = Audit(game, *datasets[seed])
                    np.testing.assert_allclose(audits[seed].w0, read(seed, 'exact_audit')['worst'][0],
                                               atol=1e-7, rtol=0)
                rows = [run_one(cfg, seed, k, arm, folder, sim, datasets[seed], audits[seed])
                        for arm in ARMS]
                for key in ['train_seed', 'target', 'sampled_hands']:
                    if len({r[key] for r in rows}) != 1:
                        raise ArithmeticError(f'Unmatched {key}')
                count += 1
                progress('matched', completed=count, total=total)
                if count in (1, total) or count % 3 == 0:
                    try:
                        from scripts.report_dual_ablation import report
                        report(folder)
                    except Exception:
                        traceback.print_exc()
                        if count == total:
                            raise
        progress('done', triples=count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=DEFAULT)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = config(args.config)
    if args.smoke:
        cfg.update(output_root='outputs_dual_ablation_smoke', seeds=[11], expansion_blocks=1,
                   br_steps=4096, device='cpu')
        cfg['relative'].update(dual_every=2048, repair_steps=2048, dual_episodes=128,
                               selection_episodes=256, audit_episodes=512)
    experiment(cfg)
