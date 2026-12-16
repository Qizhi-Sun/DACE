import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from dace.context import _ensemble
from dace.engine import Game, play, rule_policy, save_policy, uniform_policy
from dace.offline_candidates import CandidateAgent, load_candidate_agent
from dace.experiment import file_hash
from scripts.train_candidates import fit_candidates
from dace.poker import ActorPolicy, audited_worst, sequence_payoffs


@pytest.mark.parametrize('extra', [0., .005])
def test_training_candidates_are_independently_safe_without_incurring_test_information(extra):
    game = Game('kuhn_poker')
    own = [uniform_policy(game, 'a'), rule_policy(game, 'b', 1), rule_policy(game, 'c', 2)]
    rivals = [uniform_policy(game, 'd'), rule_policy(game, 'e', 3)]
    target = rule_policy(game, 'target', 4)
    M = np.array([[game.exact_tree.evaluate(a, b)[0] for b in rivals] for a in own])
    R = np.array([[game.exact_tree.evaluate(a, target)[0]] for a in own])
    gains, flow = sequence_payoffs(game, own, rivals, M)
    wrapped = [ActorPolicy(game, a) for a in own]
    result = fit_candidates(game, own, gains, flow, M, R, 0., .025, extra, [target], wrapped)
    assert result['target_ids'][0] == 'pool_nash'
    if extra:
        assert result['target_ids'] == ['pool_nash', target.policy_id, 'mean_training_target']
    for x, w in zip(result['weights'], result['worst_returns']):
        assert np.isclose(sum(x), 1.)
        assert np.min(x @ M) >= result['pool_floor'] - 1e-8
        assert audited_worst(game, wrapped, np.asarray(x)) == pytest.approx(w, abs=1e-10)
        assert w >= result['baseline_worst'] - extra


def test_loader_uses_only_own_actors_predictor_and_library(tmp_path):
    game = Game('kuhn_poker')
    actors = [uniform_policy(game, 'a'), rule_policy(game, 'b', 1)]
    (tmp_path/'checkpoints').mkdir()
    cfg = dict(game='kuhn_poker', game_params={}, device='cpu',
               context=dict(id_dim=4, hidden_dim=8, ensemble=1))
    cfg_path = tmp_path/'config_resolved.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg))
    model = _ensemble(game, actors, cfg)
    ids = [actor.policy_id for actor in actors]
    model_path = tmp_path/'context.pt'
    torch.save(dict(state=model.state_dict(), actors=ids), model_path)
    registry = {}
    for actor in actors:
        path = tmp_path/(actor.policy_id+'.pt')
        save_policy(actor, path)
        registry[actor.policy_id] = dict(path=path.name, sha256=file_hash(path))
    checkpoint = tmp_path/'checkpoints/0000.json'
    checkpoint.write_text(json.dumps(dict(P=ids, registry=registry)))
    library = dict(format_version=1, version=0, actor_ids=ids, actor_hashes=[registry[a]['sha256'] for a in ids],
                   checkpoint_sha256=file_hash(checkpoint), config_sha256=file_hash(cfg_path),
                   context_sha256=file_hash(model_path), weights=[[.5,.5], [1.,0.]],
                   worst_returns=[0.,.1], baseline_worst=0., extra=0.)
    library_path = tmp_path/'library.json'
    library_path.write_text(json.dumps(library))
    agent = load_candidate_agent(tmp_path, library_path, rng=np.random.default_rng(1))
    index, x = agent.begin_episode()
    np.testing.assert_allclose(x, [.5,.5])
    trajectory, reward = play(game, actors[index], actors[1], 102)
    agent.end_episode(trajectory, reward)
    _, selected = agent.begin_episode()
    expected = agent.weights[np.argmax(agent.weights @ agent.prediction)]
    np.testing.assert_array_equal(selected, expected)
    agent.reset()
    np.testing.assert_allclose(agent.begin_episode()[1], [.5,.5])
    (tmp_path/'a.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_candidate_agent(tmp_path, library_path)


def test_rejects_candidate_below_published_safety_floor():
    library = dict(actor_ids=['one'], weights=[[1.], [1.]], worst_returns=[0., -.01],
                   baseline_worst=0., extra=.005)
    with pytest.raises(ValueError, match='best-response audit'):
        CandidateAgent([SimpleNamespace(policy_id='one')], [], library, np.random.default_rng(1))
