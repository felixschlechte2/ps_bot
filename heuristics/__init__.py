"""Loads heuristics from heuristics/definitions.py for the bots."""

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


@dataclass
class Heuristic:
    name: str
    start: list[float] | None = None  # weight tables
    end: list[float] | None = None
    function: Callable[[dict, float], float] | None = None  # Python functions

    @property
    def is_linear(self) -> bool:
        return self.function is None


def get(name: str) -> Heuristic:
    if name not in HEURISTICS:
        raise ValueError(f"unknown heuristic '{name}'; defined: {', '.join(HEURISTICS)}")
    spec = HEURISTICS[name]
    if callable(spec):
        return Heuristic(name, function=spec)
    start = [0.0] * len(FEATURES)
    end = [0.0] * len(FEATURES)
    for feature, weight in spec.items():
        if feature not in FEATURES:
            raise ValueError(f"heuristic '{name}': unknown feature '{feature}'")
        i = FEATURES.index(feature)
        if isinstance(weight, (tuple, list)):
            start[i], end[i] = float(weight[0]), float(weight[1])
        else:
            start[i] = end[i] = float(weight)
    return Heuristic(name, start, end)


def player_values(heuristic: Heuristic, game: ps_engine.Game) -> list[float]:
    """Value of every player in the position (Python function heuristics)."""
    progress = game.progress()
    return [
        heuristic.function(dict(zip(FEATURES, f)), progress) for f in game.features()
    ]
