"""Your heuristics. Add a new entry to HEURISTICS and use it right away:

    .venv/bin/python -m tools.tournament greedy:my_idea mcts:1000:eval=my_idea ...

Two kinds of heuristics are supported.

1. Weight tables (fast, usable everywhere: greedy bot, MCTS rollouts, MCTS
   leaf evaluation). Map feature names to weights; a weight can be a number or
   a pair (weight in the first round, weight in the last round) that is
   interpolated linearly in between. Unlisted features have weight 0.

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


def example_function(f: dict, progress: float) -> float:
    """Example of a Python-function heuristic (greedy bot only)."""
    growth = f["income_next3"] * f["rounds_left"] / 3
    return f["tokens"] + f["light_end_points"] + 0.5 * growth + 0.3 * f["harvest_value"]


HEURISTICS["example_function"] = example_function
