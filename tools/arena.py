"""Plays many games between bots and reports win rates.

Bot specs:
    random                       random legal actions (biased against ending turns)
    mcts:5000                    MCTS with 5000 iterations per action
    mcts:5000:exploration=0.7    extra MctsConfig fields as key=value

Examples (from the repository root):
    .venv/bin/python -m tools.arena random mcts:1000 --games 200
    .venv/bin/python -m tools.arena mcts:1000 mcts:5000 random --games 60

The number of specs is the number of players. Seats rotate between games so
that every bot plays every seat equally often.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("PS_BUILD_DIR", os.path.join(ROOT, "build")))

import ps_engine  # noqa: E402


class RandomBot:
    def __init__(self, seed: int, end_turn_weight: float = 0.3):
        self.rng = random.Random(seed)
        self.end_turn_weight = end_turn_weight

    def choose(self, game: ps_engine.Game) -> int:
        actions = game.legal_actions()
        others = [a for a in actions if ps_engine.describe_action(a) != ("end",)]
        if others and self.rng.random() > self.end_turn_weight:
            return self.rng.choice(others)
        return self.rng.choice(actions)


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
    if name == "random":
        return RandomBot(seed)
    if name == "mcts":
        kwargs = {}
        for part in parts:
            if "=" in part:
                key, value = part.split("=", 1)
                kwargs[key] = parse_value(value)
            else:
                kwargs["iterations"] = int(part)
        return MctsBot(seed, **kwargs)
    raise ValueError(f"unknown bot spec: {spec}")


def play_game(args) -> dict:
    """Plays one game; seat i is controlled by specs[order[i]]."""
    specs, order, seed, revolutions = args
    n = len(specs)
    bots = [make_bot(specs[order[i]], seed * 10 + i + 1) for i in range(n)]
    game = ps_engine.Game(n, revolutions)
    while game.phase != "game_over":
        game.apply(bots[game.current_player].choose(game))
    winners = game.winners()
    scores = game.final_scores()
    # Results indexed by spec, not by seat.
    win_share = [0.0] * n
    score = [0] * n
    for seat in range(n):
        win_share[order[seat]] = 1.0 / len(winners) if seat in winners else 0.0
        score[order[seat]] = scores[seat]
    return {"win_share": win_share, "score": score}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("specs", nargs="+", help="one bot spec per player (2-4)")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--revolutions", type=int, default=3)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    n = len(args.specs)
    if not 2 <= n <= 4:
        parser.error("2 to 4 bot specs required")
    for spec in args.specs:
        make_bot(spec, 0)  # validate early

    jobs = []
    for g in range(args.games):
        order = [(i + g) % n for i in range(n)]  # rotate seats
        jobs.append((args.specs, order, args.seed * 100003 + g, args.revolutions))

    start = time.time()
    results = []
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(play_game, jobs), 1):
            results.append(r)
            print(f"\r{i}/{args.games} games", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    print(f"{args.games} games, {n} players, {time.time() - start:.1f} s\n")
    print(f"{'bot':<32} {'win rate':>9} {'± 95%':>7} {'avg score':>10}")
    for i, spec in enumerate(args.specs):
        wins = [r["win_share"][i] for r in results]
        mean = sum(wins) / len(wins)
        var = sum((w - mean) ** 2 for w in wins) / max(1, len(wins) - 1)
        ci = 1.96 * math.sqrt(var / len(wins))
        avg_score = sum(r["score"][i] for r in results) / len(results)
        label = f"{spec} (#{i + 1})" if args.specs.count(spec) > 1 else spec
        print(f"{label:<32} {100 * mean:>8.1f}% {100 * ci:>6.1f}% {avg_score:>10.1f}")


if __name__ == "__main__":
    main()
