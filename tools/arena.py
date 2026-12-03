"""Plays many games between bots and reports win rates.

Bot specs: see tools/bots.py (random, greedy:<heuristic>, mcts:<iterations>[:...]).

Examples (from the repository root):
    .venv/bin/python -m tools.arena random mcts:1000 --games 200
    .venv/bin/python -m tools.arena mcts:1000 mcts:5000 random --games 60

The number of specs is the number of players. Seats rotate between games so
that every bot plays every seat equally often. Games start with one random
setup tree per player (--opening-moves), each opening played once per seat
rotation.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.bots import make_bot, ps_engine  # noqa: E402
from tools.tournament import random_opening  # noqa: E402


def play_game(args) -> dict:
    """Plays one game; seat i is controlled by specs[order[i]]."""
    specs, order, seed, revolutions, opening_moves, opening_seed = args
    n = len(specs)
    bots = [make_bot(specs[order[i]], seed * 10 + i + 1) for i in range(n)]
    game = ps_engine.Game(n, revolutions)
    random_opening(game, opening_moves, opening_seed)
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
    parser.add_argument("--opening-moves", type=int,
                        help="random actions at the start of each game (default: one random setup tree per "
                             "player; 0: off). Needed for deterministic bots like az")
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
        order = [(i + g) % n for i in range(n)]  # rotate seats; each opening once per rotation
        jobs.append((args.specs, order, args.seed * 100003 + g, args.revolutions,
                     n if args.opening_moves is None else args.opening_moves, args.seed * 100003 + g // n))

    start = time.time()
    results = []
    # forkserver: workers start fresh, so bots on a GPU work even though the
    # validation above may already have initialized CUDA in this process.
    with mp.get_context("forkserver").Pool(args.workers) as pool:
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
