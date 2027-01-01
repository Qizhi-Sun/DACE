"""Screen DACE-Switch benchmarks under uniform legal play. No training or scoring."""

import csv
from dataclasses import dataclass
from math import isclose
from random import Random
import sys

import pyspiel


@dataclass(frozen=True)
class Case:
    label: str
    game: str
    # Number of resolved player actions, excluding chance. None = Leduc board.
    cut: int | None
    draws: int = 0  # Zero means enumerate terminal histories.


CASES = (
    Case("Leduc", "leduc_poker", None),
    Case("LD-6", "liars_dice(numdice=1,dice_sides=6,bidding_rule=reset-face)", 2),
    Case(
        "II-GS-5D",
        "goofspiel(imp_info=True,num_cards=5,points_order=descending,returns_type=win_loss)",
        4,
    ),
    Case(
        "BS-2x3",
        "battleship(board_height=2,board_width=3,ship_sizes=[2],ship_values=[1.0],"
        "loss_multiplier=1.0,num_shots=3,allow_repeated_shots=False)",
        4,
    ),
    Case(
        "II-GS-5R",
        "goofspiel(imp_info=True,num_cards=5,points_order=random,returns_type=win_loss)",
        4,
    ),
    Case(
        "II-GS-7D",
        "goofspiel(imp_info=True,num_cards=7,points_order=descending,returns_type=win_loss)",
        4,
        20000,
    ),
    Case(
        "ADH-3",
        "dark_hex(board_size=3,gameversion=adh,obstype=reveal-numturns)",
        4,
        20000,
    ),
    Case("Kuhn", "kuhn_poker", 2),
)


def probe(case):
    """Count opportunities for each player, allowing a hand to end before the cut."""
    game = pyspiel.load_game_as_turn_based(case.game)
    kind = game.get_type()
    assert game.num_players() == 2 and kind.utility == pyspiel.GameType.Utility.ZERO_SUM
    assert kind.information == pyspiel.GameType.Information.IMPERFECT_INFORMATION
    assert (
        kind.provides_information_state_tensor
        and kind.provides_information_state_string
    )
    if case.game.startswith("goofspiel"):
        # Check the wrapper on every possible opening prize. The second
        # bidder must see the same input whichever secret bid was entered.
        root = game.new_initial_state()
        openings = (
            [root.child(a) for a, _ in root.chance_outcomes()]
            if root.is_chance_node()
            else [root]
        )
        for opening in openings:
            views = set()
            for bid in opening.legal_actions():
                pending = opening.child(bid)
                assert pending.current_player() == 1
                views.add(
                    (
                        pending.information_state_string(1),
                        tuple(pending.information_state_tensor(1)),
                        tuple(pending.legal_actions()),
                    )
                )
            assert len(views) == 1
    rng = Random(20270101)
    groups = [set(), set()]
    leaves = 0
    mass = [0.0] * 4  # Bit mask of players with a non-forced move after the cut.
    reach = 0.0

    def visit(state, moves, after, mask, prob):
        nonlocal reach, leaves
        if state.is_terminal():
            leaves += 1
            mass[mask] += prob
            return
        chance = state.is_chance_node()
        if chance:
            edges = state.chance_outcomes()
        else:
            seat = state.current_player()
            if not after:
                # Snapshot BOTH players now. Never include the next player's move.
                after = (
                    moves == case.cut
                    if case.cut is not None
                    else "[Public:" in state.information_state_string(seat)
                )
                if after:
                    reach += prob
                    for i in range(2):
                        groups[i].add(state.information_state_string(i))
            actions = state.legal_actions()
            if after and len(actions) > 1:
                mask |= 1 << seat
            if case.draws:
                actions = [rng.choice(actions)]
            edges = [(a, 1 / len(actions)) for a in actions]
        if case.draws and chance:
            ids, weights = zip(*edges)
            edges = [(rng.choices(ids, weights)[0], 1.0)]
        for action, weight in edges:
            visit(
                state.child(action), moves + int(not chance), after, mask, prob * weight
            )

    n = case.draws or 1
    for _ in range(n):
        visit(game.new_initial_state(), 0, False, 0, 1 / n)
    assert isclose(sum(mass), 1.0, abs_tol=1e-9)
    return (
        case.label,
        "sample" if case.draws else "tree",
        leaves,
        len(groups[0]),
        len(groups[1]),
        *(f"{x:.6f}" for x in (reach, mass[1] + mass[3], mass[2] + mass[3], mass[3])),
    )


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "game",
            "method",
            "paths",
            "groups0",
            "groups1",
            "reach",
            "choice0",
            "choice1",
            "both",
        )
    )
    for case in CASES:
        writer.writerow(probe(case))
