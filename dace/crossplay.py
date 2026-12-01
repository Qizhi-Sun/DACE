"""Play adaptive DACE against independently trained fixed deployments."""
import numpy as np
import pandas as pd
from scipy.stats import t

from dace.engine import play
from dace.experiment import stream


def leduc_swap_seat(observation):
    """Invert the two seat bits in OpenSpiel's two-player Leduc information tensor."""
    swapped = observation.copy()
    swapped[:2] = observation[1::-1]
    return swapped


class SwappedLeducPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.policy_id = policy.policy_id

    def act(self, observation, legal, rng):
        return self.policy.act(leduc_swap_seat(observation), legal, rng)


def play_matches(game, actors, make_agent, rivals, probs, seed, hands, matches, position, opponent):
    for match in range(matches):
        match_seed = stream(seed, "head-to-head", hands, match)
        agent = make_agent(stream(match_seed, "dace-meta"))
        rival_rng = np.random.default_rng(stream(match_seed, "rival-meta"))
        for episode in range(1, hands + 1):
            our_index, mixture = agent.begin_episode()
            rival = rivals[int(rival_rng.choice(len(rivals), p=probs))]
            actor = actors[our_index]
            trajectory, reward = play(game, actor, rival, stream(match_seed, "hand", episode))
            agent.end_episode(trajectory, reward)
            yield dict(seed=seed, opponent=opponent, position=position, match=match, episode=episode,
                       reward=reward, raw_chips=reward*game.scale, actor=actor.policy_id,
                       rival=rival.policy_id, mixture=mixture.tolist(), lp_errors=len(agent.errors))


def summarize_matches(frame):
    """Balance roles at the match level, preserving positive/negative/tie information."""
    scores = frame.groupby(["opponent", "position", "match"], as_index=False).agg(
        score=("reward", "sum"), hands=("reward", "size"))
    a = scores[scores.position.eq("first")]
    b = scores[scores.position.eq("second")]
    paired = a.merge(b, on=["opponent", "match"], how="outer", suffixes=("_a","_b"),
                     validate="one_to_one", indicator=True)
    if not paired._merge.eq("both").all() or not paired.hands_a.eq(paired.hands_b).all():
        raise ValueError("Each match needs the same number of hands in both roles")
    balanced = paired[["opponent", "match"]].assign(
        position="balanced", score=paired.score_a + paired.score_b,
        hands=paired.hands_a + paired.hands_b)
    rows = []
    for (opponent,position), block in pd.concat([scores,balanced]).groupby(["opponent", "position"]):
        means = block.score/block.hands
        n = len(block)
        estimate = float(means.mean())
        margin = float(t.ppf(.975,n-1)*means.sem()) if n > 1 else np.nan
        wins = int((block.score > 1e-12).sum())
        losses = int((block.score < -1e-12).sum())
        rows.append(dict(opponent=opponent, position=position, matches=n, hands=int(block.hands.sum()),
                         avg_hand_return=estimate, low95=estimate-margin, high95=estimate+margin,
                         win=wins, tie=n-wins-losses, loss=losses))
    return pd.DataFrame(rows)
