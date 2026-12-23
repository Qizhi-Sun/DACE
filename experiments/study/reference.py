"""Supplementary average strategies. Count only non-chance decision nodes."""

import os
import random

import cloudpickle
import numpy as np
import torch
from open_spiel.python import rl_environment
from open_spiel.python.algorithms.outcome_sampling_mccfr import OutcomeSamplingSolver
from open_spiel.python.pytorch.nfsp import NFSP

from dace.banks import TabularPolicy
from dace.experiment import json_file, stream
from experiments.robust import LeducForm


class CountedCFR(OutcomeSamplingSolver):
    steps = 0

    def _episode(self, state, *args, **kwargs):
        self.steps += int(state.current_player() >= 0)
        return super()._episode(state, *args, **kwargs)


class Average:
    def __init__(self, network):
        self.model = network.eval()

    @torch.no_grad()
    def batch_probs(self, obs, masks):
        logits = self.model(torch.tensor(obs, dtype=torch.float32))
        return (
            logits.masked_fill(~torch.as_tensor(masks, dtype=torch.bool), -torch.inf)
            .double()
            .softmax(1)
            .numpy()
        )


def tabulate(game, policy):
    rows = {}

    def visit(s):
        if s.is_terminal():
            return
        if s.current_player() == 0:
            key = game.inputs(s, 0)[0].astype("float32").tobytes()
            if key not in rows:
                row = np.zeros(game.n_actions)
                for i, p in policy.action_probabilities(s).items():
                    row[i] = p
                rows[key] = row
        for a in s.legal_actions():
            visit(s.child(a))

    visit(game.game.new_initial_state())
    return TabularPolicy("cfr", rows)


def run(folder, t, seed, trial):
    game = t.sim.game
    form = LeducForm(game)
    n = 2 * (t.spec["warm"] + t.spec["blocks"]) * t.steps
    folder.mkdir(parents=True, exist_ok=True)
    for name in ["mccfr", "nfsp"]:
        dst = folder / f"{name}.npz"
        if dst.exists() and (folder / f"{name}.json").exists():
            continue
        state = folder / f"{name}.pt"
        key = stream(seed, name, trial)
        np.random.seed(key)
        random.seed(key)
        torch.manual_seed(key)
        env = rl_environment.Environment(game.game)
        env.seed(key)
        if state.exists():
            steps, obj, chance, rng, py, th = torch.load(
                state, weights_only=False, map_location="cpu"
            )
            env._chance_event_sampler = chance
            np.random.set_state(rng)
            random.setstate(py)
            torch.set_rng_state(th)
        else:
            steps = 0
            if name == "mccfr":
                obj = CountedCFR(game.game)
            else:
                obj = [
                    NFSP(
                        i,
                        env.observation_spec()["info_state"][0],
                        game.n_actions,
                        [128, 128],
                        512 if t.spec["smoke"] else 200000,
                        0.1,
                        batch_size=32 if t.spec["smoke"] else 128,
                        min_buffer_size_to_learn=32 if t.spec["smoke"] else 1000,
                        replay_buffer_capacity=1024 if t.spec["smoke"] else 100000,
                        seed=key + i,
                        learn_every=16 if t.spec["smoke"] else 64,
                        device="cpu",
                    )
                    for i in range(2)
                ]
        checkpoint = steps
        # Complete the current hand (or pair of traversals), never exceed the step cap.
        while steps + (2 if name == "mccfr" else 1) * game.game.max_game_length() <= n:
            if name == "mccfr":
                obj.iteration()
                steps = obj.steps
            else:
                ts = env.reset()
                while not ts.last():
                    player = ts.observations["current_player"]
                    ts = env.step([obj[player].step(ts).action])
                    steps += 1
                for a in obj:
                    a.step(ts)
            if steps - checkpoint >= 2 * t.steps:
                checkpoint = steps
                tmp = state.with_suffix(".pending")
                torch.save(
                    (
                        steps,
                        obj,
                        env._chance_event_sampler,
                        np.random.get_state(),
                        random.getstate(),
                        torch.get_rng_state(),
                    ),
                    tmp,
                    pickle_module=cloudpickle,
                )
                os.replace(tmp, state)
                print(name, steps, flush=True)
        a = (
            tabulate(game, obj.average_policy())
            if name == "mccfr"
            else Average(obj[0]._avg_network)
        )
        np.savez(dst, plan=form.plans(0, [a])[0])
        json_file(folder / f"{name}.json", dict(steps=steps, limit=n))
