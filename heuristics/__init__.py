"""Loads heuristics from heuristics/definitions.py for the bots.

Show the weights of a heuristic per round:
    .venv/bin/python -m heuristics basic
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("PS_BUILD_DIR", os.path.join(ROOT, "build")))

import ps_engine  # noqa: E402

from heuristics.definitions import HEURISTICS  # noqa: E402

FEATURES = list(ps_engine.FEATURE_NAMES)
NORMAL_ROUNDS = 18  # round numbers in definitions refer to the normal 18-round game
MAX_ROUNDS = ps_engine.MAX_ROUNDS


@dataclass
class Heuristic:
    name: str
    # Weight tables: weights[k] = one weight per feature when k + 1 rounds are
    # left (weights[0] = last round). Python functions: `function` instead.
    weights: list[list[float]] | None = None
    function: Callable[[dict, float], float] | None = None

    @property
    def is_linear(self) -> bool:
        return self.function is None

    def weights_at_round(self, round_number: int) -> list[float]:
        """Weights in round 1..18 of a normal game."""
        return self.weights[NORMAL_ROUNDS - round_number]


def game_time(round_number: float) -> float:
    """t in [0, 1]: 0 in round 1, 1 in round 18 (round 10 is t = 9/17 = 0.53)."""
    r = max(1.0, min(float(NORMAL_ROUNDS), round_number))
    return (r - 1) / (NORMAL_ROUNDS - 1)


def weight_at(weight, round_number: float) -> float:
    """Weight in a round of the 18-round game. Rounds before 1 (the extra
    revolution of the advanced variant) use the round-1 weight.

    weight: a number (all rounds), a pair (round 1, round 18) interpolated
    linearly, a dict {round: weight} interpolated linearly between the given
    rounds (before the first / after the last given round the value is held),
    or a function of t = game progress (t = 0 in round 1, t = 1 in round 18).
    """
    r = max(1.0, min(float(NORMAL_ROUNDS), round_number))
    if callable(weight):
        return float(weight(game_time(r)))
    if isinstance(weight, (int, float)):
        return float(weight)
    if isinstance(weight, (tuple, list)):
        if len(weight) != 2:
            raise ValueError(f"a pair needs exactly 2 values (round 1, round 18), got {weight}")
        start, end = float(weight[0]), float(weight[1])
        return start + (end - start) * (r - 1) / (NORMAL_ROUNDS - 1)
    if isinstance(weight, dict):
        if not weight:
            raise ValueError("a keyframe dict needs at least one round")
        points = sorted((float(k), float(v)) for k, v in weight.items())
        for k, _ in points:
            if not 1 <= k <= NORMAL_ROUNDS:
                raise ValueError(f"keyframe rounds must be between 1 and {NORMAL_ROUNDS}, got {k:g}")
        if r <= points[0][0]:
            return points[0][1]
        for (r0, w0), (r1, w1) in zip(points, points[1:]):
            if r <= r1:
                return w0 + (w1 - w0) * (r - r0) / (r1 - r0)
        return points[-1][1]
    raise ValueError(f"unsupported weight {weight!r}: use a number, a pair, a dict or a function of t")


def get(name: str) -> Heuristic:
    if name not in HEURISTICS:
        raise ValueError(f"unknown heuristic '{name}'; defined: {', '.join(HEURISTICS)}")
    spec = HEURISTICS[name]
    if callable(spec):
        return Heuristic(name, function=spec)
    weights = [[0.0] * len(FEATURES) for _ in range(MAX_ROUNDS)]
    for feature, weight in spec.items():
        if feature not in FEATURES:
            raise ValueError(f"heuristic '{name}': unknown feature '{feature}'")
        i = FEATURES.index(feature)
        for k in range(MAX_ROUNDS):
            rounds_left = k + 1
            try:
                weights[k][i] = weight_at(weight, NORMAL_ROUNDS + 1 - rounds_left)
            except ValueError as e:
                raise ValueError(f"heuristic '{name}', feature '{feature}': {e}") from e
    return Heuristic(name, weights=weights)


def player_values(heuristic: Heuristic, game: ps_engine.Game) -> list[float]:
    """Value of every player in the position (Python function heuristics)."""
    progress = game.progress()
    return [
        heuristic.function(dict(zip(FEATURES, f)), progress) for f in game.features()
    ]


def print_weights(name: str) -> None:
    h = get(name)
    if not h.is_linear:
        print(f"'{name}' is a Python function; it has no weight table.")
        return
    used = [i for i in range(len(FEATURES)) if any(row[i] for row in h.weights)]
    rounds = range(1, NORMAL_ROUNDS + 1)
    width = max(len(FEATURES[i]) for i in used) + 2
    print(f"{'round':<{width}}" + "".join(f"{r:>6}" for r in rounds))
    for i in used:
        print(f"{FEATURES[i]:<{width}}" + "".join(f"{h.weights_at_round(r)[i]:>6.2f}" for r in rounds))
