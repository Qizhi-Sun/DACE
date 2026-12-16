import json

import numpy as np
import pytest

from dace.engine import Game, payoff, play, rule_policy
from dace.experiment import config
from dace.relative import dual_update, max_share, option_matrix, schedule, train_rival
from dace.relative_agent import RelativeAgent
from dace.sampled_poker import PokerSampler
from scripts.train_relative import train


def test_coverage_and_safety():
    for seed in (11, 22, 33):
        ids = [schedule(seed, 17, b) for b in range(51)]
        for i in (0, 17, 34):
            assert sorted(ids[i:i+17]) == list(range(17))
    np.testing.assert_allclose(dual_update(np.array([.02, 0]), [-.1, .04], .025, 2), [0, .03])
    assert max_share(-.1, .025) == 1
    share = max_share(.125, .025)
    assert share == pytest.approx(.2)
    np.testing.assert_allclose(option_matrix([.4, .6], [share]), [[.4,.6,0],[.32,.48,.2]])


def test_relative_response_signs(monkeypatch):
    def inspect(game, pool, probs, player, steps, seed, cfg, name, own, **kwargs):
        assert pool == ['a', 'b', 'new'] and player == 1
        # A values 0.1, 0.2 and -0.3, hence the signed B mean is 0.24.
        signed = -np.array([.1, .2, -.3]) * kwargs['reward_signs']
        assert probs @ signed == pytest.approx(.24)
    monkeypatch.setattr('dace.relative._train', inspect)
    train_rival(None, ['a','b'], np.array([.2,.8]), 'new', {'relative':{'search_steps':10}}, 1, 'b')


@pytest.mark.parametrize('name', ['kuhn_poker', 'leduc_poker'])
def test_sampled_matches_exact_on_mixtures(name):
    game = Game(name)
    actors = [rule_policy(game, str(i), i) for i in range(2)]
    rival = rule_policy(game, 'rival', 11)
    weights = [.3, .7]
    expected = sum(w * payoff(game, a, rival, 0, 1, exact=True)[0] for w, a in zip(weights, actors))
    sim = PokerSampler(game)
    draws = sim.draw(actors, weights, rival, 12, 50000)
    np.testing.assert_array_equal(draws, sim.draw(actors, weights, rival, 12, 50000))
    assert abs(draws.mean() - expected) < 5 * draws.std() / np.sqrt(len(draws))


def test_sampled_pipeline_resume_and_selection(tmp_path):
    cfg = config('configs/leduc_relative_smoke.yaml')
    cfg.update(output_root=str(tmp_path), game='kuhn_poker', label='kuhn')
    train(cfg, 11)
    run = tmp_path / 'kuhn' / 'relative' / '11'
    state = json.loads((run/'population.json').read_text())
    assert len(state['risks']) == 6 and state['completed_blocks'] == 2
    block = json.loads((run / 'blocks' / '0000.json').read_text())
    assert len(block['dual'][0]['lam']) == 2 and len(block['dual'][-1]['lam']) == 3
    assert len(block['searches']) == 3 and block['stats']['actual_steps'] == 192
    files = [run / name for name in ['population.json', 'context.pt', 'frozen.json', 'exact_audit.json']]
    before = [p.stat().st_mtime_ns for p in files]
    train(cfg, 11)
    assert [p.stat().st_mtime_ns for p in files] == before
    agent = RelativeAgent(run, 11)
    game = Game(cfg['game'])
    rival = rule_policy(game, 'b', 3)
    for i in range(3):
        idx, x = agent.begin_episode()
        if i == 0:
            np.testing.assert_allclose(x, state['anchor'] + [0.]*(len(x) - len(state['anchor'])))
        assert any(np.array_equal(x, row) for row in agent.options)
        agent.end_episode(*play(game, agent.actors[idx], rival, i))
