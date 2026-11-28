"""Warm-start data: games of a strong teacher bot (default MCTS + v1) recorded
in the training sample format, so the first network does not have to start
from random play.

    .venv/bin/python -m alphazero.bootstrap --games 4000 --out runs/teacher_2p.npz
    .venv/bin/python -m alphazero.train --run runs/az1 --init-data runs/teacher_2p.npz --pretrain-steps 3000

Policy targets are the teacher's root visit distributions, value targets the
game results (plus the teacher's win estimates as search values).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import alphazero  # noqa: E402,F401
import ps_engine  # noqa: E402
from tools.bots import make_bot  # noqa: E402

DEFAULT_TEACHER = "mcts:3000:eval=v1:rounds=2"


def teacher_game(job) -> dict:
    """Plays one game with the teacher on every seat; returns its samples."""
    spec, seed, players, revolutions, temperature_moves = job
    rng = random.Random(seed)
    bots = [make_bot(spec, seed * 10 + i + 1) for i in range(players)]
    game = ps_engine.Game(players, revolutions)
    records = []  # (state bytes, player to move, policy, search value per actual player)
    decisions = 0
    while game.phase != "game_over":
        legal = game.legal_actions()
        if len(legal) == 1:
            game.apply(legal[0])
            continue
        p = game.current_player
        chosen = bots[p].choose(game)
        stats = bots[p].mcts.stats()
        children = [c for c in stats["children"] if c["visits"] > 0]
        total = sum(c["visits"] for c in children)
        if total == 0:  # no search happened; nothing to learn
            game.apply(chosen)
            continue
        rot = game.sun  # canonical rotation: the sun moves to position 0
        policy = [(ps_engine.to_canonical(c["action"], rot), c["visits"] / total) for c in children]
        records.append((game.state_bytes(), p, policy, stats["win_chances"]))
        if decisions < temperature_moves:  # sample for variety, like self-play
            weights = [c["visits"] for c in children]
            chosen = rng.choices([c["action"] for c in children], weights)[0]
        decisions += 1
        game.apply(chosen)

    winners, scores = game.winners(), game.final_scores()
    out = {"states": [], "win": [], "score": [], "search": [], "policy": []}
    for state, p, policy, values in records:
        seats = [(p + k) % players for k in range(players)]
        pad = [0.0] * (ps_engine.MAX_PLAYERS - players)
        out["states"].append(np.frombuffer(state, np.uint8))
        out["win"].append([(1.0 / len(winners)) if s in winners else 0.0 for s in seats] + pad)
        out["score"].append([float(scores[s]) for s in seats] + pad)
        # MCTS with a heuristic scores each player separately; as a target the
        # win estimates must be a distribution over the players.
        if values and sum(values) > 0:
            out["search"].append([values[s] / sum(values) for s in seats] + pad)
        else:
            out["search"].append(out["win"][-1])
        out["policy"].append(policy)
    out["revolutions"] = revolutions
    return out


def to_samples(games: list[dict]) -> dict:
    """Joins game records into the format of SelfPlayPool.take_samples()."""
    states, win, score, search, revolutions, offsets, actions, probs = [], [], [], [], [], [0], [], []
    for g in games:
        for i, policy in enumerate(g["policy"]):
            states.append(g["states"][i])
            win.append(g["win"][i])
            score.append(g["score"][i])
            search.append(g["search"][i])
            revolutions.append(g["revolutions"])
            actions += [a for a, _ in policy]
            probs += [q for _, q in policy]
            offsets.append(len(actions))
    n = len(states)
    return {
        "states": np.array(states, np.uint8).reshape(n, ps_engine.STATE_BYTES),
        "revolutions": np.array(revolutions, np.uint8),
        "shadow_restriction": np.zeros(n, np.uint8),
        "win_share": np.array(win, np.float32).reshape(n, ps_engine.MAX_PLAYERS),
        "score": np.array(score, np.float32).reshape(n, ps_engine.MAX_PLAYERS),
        "search_value": np.array(search, np.float32).reshape(n, ps_engine.MAX_PLAYERS),
        "policy_offsets": np.array(offsets, np.int64),
        "policy_actions": np.array(actions, np.int16),
        "policy_probs": np.array(probs, np.float32),
    }


def save_samples(path: str, samples: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **samples)


def load_samples(path: str) -> dict:
    data = np.load(path)
    return {key: data[key] for key in data.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER, help="bot spec (tools/bots.py), MCTS based")
    parser.add_argument("--player-counts", default="2,3,4")
    parser.add_argument("--revolutions", type=int, default=3)
    parser.add_argument("--temperature-moves", type=int, default=20)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    counts = [int(x) for x in args.player_counts.split(",")]
    if not args.teacher.startswith("mcts"):
        parser.error("the teacher must be an MCTS bot (its visit counts are the policy targets)")
    jobs = [(args.teacher, args.seed * 100_003 + g, counts[g % len(counts)], args.revolutions,
             args.temperature_moves) for g in range(args.games)]
    start = time.time()
    games = []
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for i, g in enumerate(pool.imap_unordered(teacher_game, jobs), 1):
            games.append(g)
            if i % 50 == 0 or i == len(jobs):
                print(f"\r{i}/{len(jobs)} games, {time.time() - start:.0f} s", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    samples = to_samples(games)
    save_samples(args.out, samples)
    print(f"{len(samples['revolutions'])} positions from {len(games)} games -> {args.out}")


if __name__ == "__main__":
    main()
