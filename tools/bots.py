"""Bot specs shared by the arena, the tournament and the UI.

    random                          random legal actions
    greedy:<heuristic>              best action after one step by the heuristic
    mcts:<iterations>[:option...]   MCTS; options as key=value:
        ms=<milliseconds>           thinking time per decision (instead of or in
                                    addition to a fixed number of iterations)
        eval=<heuristic>            use the heuristic in MCTS (weight tables only)
        greedy=<p>                  rollout steps play greedy with probability p
        rounds=<n>                  stop rollouts after n rounds and evaluate
                                    (0 = evaluate the leaf directly)
        exploration=, score_weight=, eval_scale=, time_limit_ms=, ...
                                    any other ps_engine.Mcts argument

    az:<checkpoint>[:option...]     AlphaZero network with PUCT search; checkpoint
                                    is a .pt file, a run directory or 'latest';
        sims=<n>                    simulations per decision (default 200)
        leaves=<n>, c_puct=, fpu_reduction=, threads=, device=

Examples: mcts:2000:eval=basic:rounds=2   mcts:ms=50:eval=basic:greedy=0.2

To compare bots fairly, prefer equal thinking time (ms=...): heuristic
rollouts are much slower or faster per iteration than random ones.
"""

from __future__ import annotations

import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("PS_BUILD_DIR", os.path.join(ROOT, "build")))

import ps_engine  # noqa: E402

import heuristics  # noqa: E402

MCTS_ALIASES = {"greedy": "rollout_greedy_prob", "rounds": "rollout_rounds", "ms": "time_limit_ms"}


class RandomBot:
    """Random legal actions; ends the turn only with some probability so that
    games fill the board instead of passing all the time."""

    def __init__(self, seed: int, end_turn_weight: float = 0.3):
        self.rng = random.Random(seed)
        self.end_turn_weight = end_turn_weight

    def choose(self, game: ps_engine.Game) -> int:
        actions = game.legal_actions()
        others = [a for a in actions if ps_engine.describe_action(a) != ("end",)]
        if others and self.rng.random() > self.end_turn_weight:
            return self.rng.choice(others)
        return self.rng.choice(actions)


class GreedyBot:
    """C++ greedy bot for weight-table heuristics."""

    def __init__(self, heuristic: heuristics.Heuristic, seed: int):
        self.greedy = ps_engine.Greedy(heuristic.weights, seed=seed)

    def choose(self, game: ps_engine.Game) -> int:
        return self.greedy.choose(game)


class PythonGreedyBot:
    """Greedy bot for Python-function heuristics (slower)."""

    def __init__(self, heuristic: heuristics.Heuristic, seed: int):
        self.heuristic = heuristic
        self.rng = random.Random(seed)

    def choose(self, game: ps_engine.Game) -> int:
        me = game.current_player
        best, best_value = [], float("-inf")
        for action in game.legal_actions():
            nxt = game.clone()
            nxt.apply(action)
            if nxt.phase == "game_over":
                scores = nxt.final_scores()
                value = 1000.0 * (scores[me] - max(s for i, s in enumerate(scores) if i != me))
            else:
                values = heuristics.player_values(self.heuristic, nxt)
                value = values[me] - max(v for i, v in enumerate(values) if i != me)
            if value > best_value + 1e-9:
                best, best_value = [action], value
            elif value > best_value - 1e-9:
                best.append(action)
        return self.rng.choice(best)


class MctsBot:
    def __init__(self, seed: int, **kwargs):
        self.mcts = ps_engine.Mcts(seed=seed, **kwargs)

    def choose(self, game: ps_engine.Game) -> int:
        return self.mcts.search(game)


def parse_value(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    return text


def make_bot(spec: str, seed: int):
    name, *parts = spec.split(":")
    if name == "random" and not parts:
        return RandomBot(seed)
    if name == "greedy" and len(parts) == 1:
        h = heuristics.get(parts[0])
        return GreedyBot(h, seed) if h.is_linear else PythonGreedyBot(h, seed)
    if name == "mcts":
        kwargs = {}
        for part in parts:
            if "=" not in part:
                kwargs["iterations"] = int(part)
                continue
            key, value = part.split("=", 1)
            if key == "eval":
                h = heuristics.get(value)
                if not h.is_linear:
                    raise ValueError("MCTS needs a weight-table heuristic, not a Python function")
                kwargs["eval_weights"] = h.weights
            else:
                kwargs[MCTS_ALIASES.get(key, key)] = parse_value(value)
        if "time_limit_ms" in kwargs and "iterations" not in kwargs:
            kwargs["iterations"] = 1_000_000_000  # thinking time is the only limit
        return MctsBot(seed, **kwargs)
    if name == "az" and parts:
        from alphazero.bot import AzBot  # imports torch only when needed

        kwargs = {}
        for part in parts[1:]:
            key, value = part.split("=", 1)
            kwargs[{"sims": "simulations"}.get(key, key)] = parse_value(value)
        return AzBot(parts[0], seed=seed, **kwargs)
    raise ValueError(f"unknown bot spec '{spec}' (see tools/bots.py)")
