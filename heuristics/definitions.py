"""Your heuristics. Add a new entry to HEURISTICS and use it right away:

    .venv/bin/python -m tools.tournament greedy:my_idea mcts:1000:eval=my_idea ...

Two kinds of heuristics are supported.

1. Weight tables (fast, usable everywhere: greedy bot, MCTS rollouts, MCTS
   leaf evaluation). Map feature names to weights. Unlisted features have
   weight 0. A weight can be
     - a number:                   the same in every round
     - a pair (round 1, round 18): a straight line from the first to the last round
     - a dict {round: weight}:     keyframes; straight lines between the given
                                   rounds, the first/last value is held before/after
       e.g. "seeds_on_board": {1: 0.8, 12: 0.8, 14: 0.4, 15: 0.0}
     - a function of t:            t = game progress, 0 in round 1 and 1 in
                                   round 18 (t = (round - 1) / 17)
       e.g. "tokens": lambda t: min(1, 1.6 * t)
   Rounds are numbered 1..18 as in a normal game. In the advanced variant with
   24 rounds, weights follow the rounds left (round 18 = last round), and the
   6 extra early rounds use the round-1 weights.
   Show the resulting weights per round:  .venv/bin/python -m heuristics <name>

2. Python functions (flexible, but slow: only for the greedy bot). Signature:
   fn(f: dict[str, float], progress: float) -> float, where `f` holds the
   features of one player and progress goes from 0 (start) to 1 (last round).

In both cases the bot compares the value of the player to move with the best
opponent's value.

Available features (see engine/include/ps/features.hpp):
    tokens               points from collected scoring tokens
    light                current light points
    light_end_points     points the light would give at game end
    income_next          light earned at the next sun position (current board)
    income_next3         average light over the next 3 sun positions
    seeds_on_board, small_on_board, medium_on_board, large_on_board
    pieces_on_board      all own seeds and trees on the board (tie-break)
    board_leaves         sum of soil leaves under all own pieces
    large_leaves         sum of soil leaves under own large trees
    harvest_value        token points if all own large trees were harvested now
    available_seeds, available_small, available_medium, available_large
    player_board_pieces  pieces still to buy on the player board
    shadowed_trees_next  own trees without light at the next sun position
    rounds_left          same for every player (useful in Python functions)
    Harvest timing (one action per space and turn, so a piece needs one own
    turn per remaining step: seed 4 turns, small 3, medium 2, large 1):
    turns_left           own turns still to come, including the current one
    harvestable_trees    own pieces that can still be harvested in time
    harvestable_light_needed  light to grow and harvest all of those
    harvestable_value    token points they would bring (tokens still left,
                         richest soil first; ignores what opponents take)
    dead_pieces          own pieces that can no longer be harvested
"""

HEURISTICS = {
    # Only the current score: tokens plus end points for leftover light.
    "score": {
        "tokens": 1.0,
        "light_end_points": 1.0,
    },
    # A first guess: early on, light income and growing trees matter; towards
    # the end, only points and harvestable trees count.
    "basic": {
        "tokens": 1.0,
        "light": (0.3, 0.0),
        "light_end_points": (0.0, 1.0),
        "income_next3": (2.0, 0.0),
        "seeds_on_board": (0.8, 0.0),
        "small_on_board": (2.0, 0.0),
        "medium_on_board": (3.5, 0.5),
        "large_on_board": (5.0, 1.0),
        "harvest_value": (0.0, 0.5),
        "board_leaves": (0.3, 0.0),
        # Bought pieces are worth something, otherwise buying looks like a
        # pure loss of light and the bot never buys.
        "available_seeds": (0.5, 0.0),
        "available_small": (1.2, 0.0),
        "available_medium": (2.2, 0.0),
        "available_large": (3.5, 0.0),
    },
}


# --- v1: first own scoring function ------------------------------------------
# score = w1(t) * tokens + w2(t) * tree value + w3(t) * light, t = 0 in round 1
# and 1 in round 18.
#   w1 = 1                              tokens are final points
#   w2 = max(0, min(1, 3 - 3.2 t))      1 until t = 0.625 (round 11.6), 0 from
#                                       t = 0.9375 (round 16.9)
#   w3 = 1 until t = 0.7, then a straight line down to `light_end` at t = 1
# Tree values: each conversion step (buy, plant, grow) must not look like a
# loss when light is worth 1 point, so every piece is worth at least what was
# spent on it (light and bought pieces), plus a small bonus.

V1_ON_BOARD = {"seeds_on_board": 2.5, "small_on_board": 6.0, "medium_on_board": 11.5, "large_on_board": 19.0}
V1_AVAILABLE = {"available_seeds": 1.0, "available_small": 2.0, "available_medium": 3.0, "available_large": 4.0}


def v1_tree_weight(t: float) -> float:
    return max(0.0, min(1.0, 3 - 3.2 * t))


def v1_light_weight(t: float, light_end: float) -> float:
    if t <= 0.7:
        return 1.0
    return 1.0 + (light_end - 1.0) * (t - 0.7) / 0.3


def make_v1(light_end: float) -> dict:
    spec = {
        "tokens": 1.0,
        "light": lambda t: v1_light_weight(t, light_end),
    }
    for feature, value in {**V1_ON_BOARD, **V1_AVAILABLE}.items():
        spec[feature] = lambda t, value=value: value * v1_tree_weight(t)
    return spec


HEURISTICS["v1"] = make_v1(light_end=0.2)
HEURISTICS["v1_light015"] = make_v1(light_end=0.15)


def example_function(f: dict, progress: float) -> float:
    """Example of a Python-function heuristic (greedy bot only)."""
    growth = f["income_next3"] * f["rounds_left"] / 3
    return f["tokens"] + f["light_end_points"] + 0.5 * growth + 0.3 * f["harvest_value"]


HEURISTICS["example_function"] = example_function
