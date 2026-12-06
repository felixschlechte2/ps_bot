"""Round-robin tournament between bots with win rates and Elo ratings.

Every combination of bots plays --games games (seats rotate), or, with
--tables, random mixed tables of different bots are drawn (each bot about
equally often; for 3-4 players with many bots, where all combinations would be
far too many). Games start with one random setup tree per player
(--opening-moves), and each random opening is played once per seat rotation,
so use a multiple of --players for --games. Each game is turned into pairwise
results (winner beats everyone, the others are ordered by score; equal =
draw), and Elo ratings are fitted to all pairwise results
(Bradley-Terry maximum likelihood, the statistically exact form of Elo for a
fixed set of games). 95% intervals come from bootstrapping over games.

Examples (from the repository root):
    .venv/bin/python -m tools.tournament random greedy:basic mcts:1000 --games 100
    .venv/bin/python -m tools.tournament mcts:1000 mcts:1000:eval=basic:rounds=2 \\
        mcts:3000 --games 200 --out results/eval_vs_plain.json
    .venv/bin/python -m tools.tournament random mcts:300 mcts:1000 greedy:basic --players 4

Bot specs: see tools/bots.py. A wildcard in an az checkpoint path adds one bot
per matching file: az:runs/az1/checkpoints/iter_*.pt:sims=200

With --out, every finished game is appended to <out>.games.jsonl; running the
same command again after an interruption skips the games already played.

Fixed reference: mcts:1000 is always rated 2000 (it is added automatically if
it is not listed), so ratings from different tournaments are comparable.
mcts:1000 uses a fixed number of simulations, so its strength does not depend
on hardware or load. On this scale the random bot is at about 1000. Use
--anchor/--anchor-rating for another reference, or --no-reference to anchor
the first listed bot instead without adding mcts:1000.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.bots import make_bot, ps_engine  # noqa: E402


# Fixed Elo reference shared by all tournaments.
REFERENCE_BOT = "mcts:1000"
REFERENCE_RATING = 2000.0


# --- Playing -----------------------------------------------------------------


def random_opening(game, moves: int, seed: int) -> None:
    """Plays `moves` uniformly random legal actions (the first setup trees)."""
    rng = random.Random(seed)
    for _ in range(moves):
        if game.phase == "game_over":
            break
        game.apply(rng.choice(game.legal_actions()))


def play_game(job) -> dict:
    """job = (bot specs per seat, seed, revolutions[, opening_moves, opening_seed]).
    The game starts with `opening_moves` random actions: it has no chance
    elements and the az bot plays deterministically, so without them repeated
    games between the same bots would all be identical."""
    seats, seed, revolutions, *opening = job
    bots = [make_bot(spec, seed * 10 + i + 1) for i, spec in enumerate(seats)]
    game = ps_engine.Game(len(seats), revolutions)
    if opening:
        random_opening(game, *opening)
    while game.phase != "game_over":
        game.apply(bots[game.current_player].choose(game))
    return {"seats": seats, "scores": game.final_scores(), "winners": game.winners()}


def make_jobs(specs: list[str], players: int, games: int, seed: int, revolutions: int,
              opening_moves: int = 0) -> list:
    jobs = []
    for combo in itertools.combinations(range(len(specs)), players):
        for g in range(games):
            # Rotate seats so every bot of the combo plays every seat; each
            # random opening is played once per rotation (paired games).
            order = [combo[(i + g) % players] for i in range(players)]
            jobs.append(([specs[i] for i in order], seed * 1_000_003 + len(jobs), revolutions,
                         opening_moves, seed * 1_000_003 + g // players))
    return jobs


def make_table_jobs(specs: list[str], players: int, tables: int, seed: int, revolutions: int,
                    opening_moves: int = 0) -> list:
    """Mixed tables as in a real tournament: `tables` random tables of
    `players` different bots, each bot about equally often (drawn from
    reshuffled rounds of all bots). Each table plays one random opening once
    per seat rotation, so every bot of the table plays every seat."""
    rng = random.Random(seed)
    queue: list[int] = []
    jobs = []
    for t in range(tables):
        table: list[int] = []
        while len(table) < players:
            if not any(b not in table for b in queue):
                fresh = list(range(len(specs)))
                rng.shuffle(fresh)
                queue += fresh
            table.append(queue.pop(next(k for k, b in enumerate(queue) if b not in table)))
        for r in range(players):
            order = table[r:] + table[:r]
            jobs.append(([specs[i] for i in order], seed * 1_000_003 + len(jobs), revolutions,
                         opening_moves, seed * 1_000_003 + 500_000 + t))
    return jobs


def expand_specs(specs: list[str]) -> list[str]:
    """az specs with a wildcard in the checkpoint path become one spec per
    matching file (sorted), e.g. az:runs/az1/checkpoints/iter_*.pt:sims=200."""
    out = []
    for spec in specs:
        kind, _, rest = spec.partition(":")
        path, sep, options = rest.partition(":")
        if kind == "az" and any(c in path for c in "*?["):
            matches = sorted(glob.glob(path))
            if not matches:
                raise ValueError(f"no checkpoint matches {path}")
            out += [f"az:{m}{sep}{options}" for m in matches]
        else:
            out.append(spec)
    return out


def short_name(spec: str) -> str:
    """az:runs/az1/checkpoints/iter_00200.pt:sims=200 -> az:iter_00200:sims=200 (for printing)."""
    kind, _, rest = spec.partition(":")
    if kind != "az":
        return spec
    path, sep, options = rest.partition(":")
    return f"az:{os.path.splitext(os.path.basename(path))[0]}{sep}{options}"


def _play_indexed(item):
    index, job = item
    return index, play_game(job)


def load_finished(path: str, header: dict) -> dict[int, dict]:
    """Games already played by an interrupted run with the same settings."""
    if not os.path.exists(path):
        return {}
    lines = []
    with open(path) as f:
        for line in f:
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:  # last line cut off by the interruption
                pass
    if not lines or lines[0].get("header") != header:
        raise SystemExit(f"{path} belongs to a tournament with other settings; delete it or use another --out")
    return {rec["job"]: rec["game"] for rec in lines[1:]}


# --- Rating ------------------------------------------------------------------


def pairwise(game: dict) -> list[tuple[str, str, float]]:
    """(a, b, score of a against b) for every pair of seats in a game."""
    seats, scores, winners = game["seats"], game["scores"], set(game["winners"])
    out = []
    for i, j in itertools.combinations(range(len(seats)), 2):
        if (i in winners) != (j in winners):
            s = 1.0 if i in winners else 0.0
        elif scores[i] != scores[j] and not (i in winners and j in winners):
            s = 1.0 if scores[i] > scores[j] else 0.0
        else:
            s = 0.5
        if seats[i] != seats[j]:
            out.append((seats[i], seats[j], s))
    return out


def fit_elo(specs: list[str], games: list[dict], anchor: str, anchor_rating: float) -> dict:
    """Bradley-Terry fit (MM algorithm) with one virtual draw per pair as prior."""
    idx = {s: i for i, s in enumerate(specs)}
    n = len(specs)
    wins = [0.0] * n
    count = [[0.0] * n for _ in range(n)]
    for i, j in itertools.combinations(range(n), 2):  # prior: one draw per pair
        count[i][j] += 1
        count[j][i] += 1
        wins[i] += 0.5
        wins[j] += 0.5
    for g in games:
        for a, b, s in pairwise(g):
            i, j = idx[a], idx[b]
            count[i][j] += 1
            count[j][i] += 1
            wins[i] += s
            wins[j] += 1 - s
    gamma = [1.0] * n
    for _ in range(2000):
        new = []
        for i in range(n):
            denom = sum(count[i][j] / (gamma[i] + gamma[j]) for j in range(n) if j != i and count[i][j])
            new.append(wins[i] / denom if denom else gamma[i])
        norm = math.exp(sum(math.log(x) for x in new) / n)
        new = [x / norm for x in new]
        done = max(abs(math.log(a / b)) for a, b in zip(new, gamma)) < 1e-10
        gamma = new
        if done:
            break
    offset = anchor_rating - 400 * math.log10(gamma[idx[anchor]])
    return {s: 400 * math.log10(gamma[idx[s]]) + offset for s in specs}


def summarize(specs: list[str], games: list[dict]) -> dict:
    stats = {s: {"games": 0, "wins": 0.0, "points": 0} for s in specs}
    matrix = {a: {b: [0.0, 0] for b in specs} for a in specs}
    for g in games:
        for seat, spec in enumerate(g["seats"]):
            st = stats[spec]
            st["games"] += 1
            st["points"] += g["scores"][seat]
            if seat in g["winners"]:
                st["wins"] += 1.0 / len(g["winners"])
        for a, b, s in pairwise(g):
            matrix[a][b][0] += s
            matrix[a][b][1] += 1
            matrix[b][a][0] += 1 - s
            matrix[b][a][1] += 1
    return {"stats": stats, "matrix": matrix}


# --- Main --------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("specs", nargs="+", help="bot specs (at least 2, all different)")
    parser.add_argument("--games", type=int, default=100, help="games per bot combination")
    parser.add_argument("--tables", type=int,
                        help="instead of all combinations: this many random mixed tables, each played once "
                             "per seat rotation (games = tables x players); for 3-4 players with many bots")
    parser.add_argument("--players", type=int, default=2, choices=(2, 3, 4))
    parser.add_argument("--revolutions", type=int, default=3)
    parser.add_argument("--opening-moves", type=int,
                        help="random actions at the start of each game (default: --players, i.e. one random "
                             "setup tree per player; 0: off). Needed for deterministic bots like az")
    parser.add_argument("--anchor", help=f"bot spec with the fixed rating (default: {REFERENCE_BOT})")
    parser.add_argument("--anchor-rating", type=float, default=REFERENCE_RATING)
    parser.add_argument("--no-reference", action="store_true",
                        help=f"do not add {REFERENCE_BOT}; anchor the first listed bot")
    parser.add_argument("--bootstrap", type=int, default=300, help="resamples for the 95%% interval")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", help="write all games and results to this JSON file; every finished game "
                                       "also goes to <out>.games.jsonl, and a rerun resumes from there")
    args = parser.parse_args()

    try:
        specs = expand_specs(args.specs)
    except ValueError as e:
        parser.error(str(e))
    if not args.no_reference and not args.anchor and REFERENCE_BOT not in specs:
        specs.append(REFERENCE_BOT)
    if len(set(specs)) != len(specs):
        parser.error("bot specs must be different (add e.g. :seed=2 to distinguish copies)")
    if len(specs) < args.players:
        parser.error(f"need at least {args.players} bots for --players {args.players}")
    anchor = args.anchor or (specs[0] if args.no_reference else REFERENCE_BOT)
    if anchor not in specs:
        parser.error("--anchor must be one of the bot specs")
    for spec in specs:
        make_bot(spec, 0)  # validate early

    opening_moves = args.players if args.opening_moves is None else args.opening_moves
    if args.tables:
        jobs = make_table_jobs(specs, args.players, args.tables, args.seed, args.revolutions, opening_moves)
    else:
        jobs = make_jobs(specs, args.players, args.games, args.seed, args.revolutions, opening_moves)

    finished: dict[int, dict] = {}
    log_file = None
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        log_path = os.path.splitext(args.out)[0] + ".games.jsonl"
        header = {"specs": specs, "players": args.players, "games": args.games, "tables": args.tables,
                  "revolutions": args.revolutions, "opening_moves": opening_moves, "seed": args.seed}
        finished = load_finished(log_path, header)
        new_log = not os.path.exists(log_path)
        if not new_log:
            with open(log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                cut_off = f.tell() > 0 and (f.seek(-1, os.SEEK_END), f.read(1))[1] != b"\n"
        log_file = open(log_path, "a")
        if not new_log and cut_off:
            log_file.write("\n")  # start after the cut-off line
        if new_log:
            log_file.write(json.dumps({"header": header}) + "\n")
            log_file.flush()
        if finished:
            print(f"resuming: {len(finished)} of {len(jobs)} games already played ({log_path})", file=sys.stderr)
    # Random order, so an interrupted run still covers all bots evenly.
    todo = [(i, job) for i, job in enumerate(jobs) if i not in finished]
    random.Random(args.seed).shuffle(todo)

    start = time.time()
    # forkserver: workers start fresh, so bots on a GPU work even though the
    # validation above may already have initialized CUDA in this process.
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for k, (i, g) in enumerate(pool.imap_unordered(_play_indexed, todo), 1):
            finished[i] = g
            if log_file:
                log_file.write(json.dumps({"job": i, "game": g}) + "\n")
                log_file.flush()
            rate = k / (time.time() - start)
            left = (len(todo) - k) / rate / 3600
            print(f"\r{len(finished)}/{len(jobs)} games, about {left:.1f} h left ", end="",
                  file=sys.stderr, flush=True)
    print(file=sys.stderr)
    if log_file:
        log_file.close()
    elapsed = time.time() - start
    games = [finished[i] for i in sorted(finished)]

    elo = fit_elo(specs, games, anchor, args.anchor_rating)
    rng = random.Random(args.seed)
    samples = {s: [] for s in specs}
    for _ in range(args.bootstrap):
        resample = [games[rng.randrange(len(games))] for _ in games]
        for s, r in fit_elo(specs, resample, anchor, args.anchor_rating).items():
            samples[s].append(r)
    interval = {}
    for s in specs:
        xs = sorted(samples[s])
        lo, hi = xs[int(0.025 * len(xs))], xs[min(len(xs) - 1, int(0.975 * len(xs)))]
        interval[s] = (lo, hi)
    summary = summarize(specs, games)

    print(f"{len(games)} games, {args.players} players per game, {elapsed:.1f} s")
    print(f"Elo anchor: {anchor} = {args.anchor_rating:.0f}\n")
    names = {s: short_name(s) for s in specs}
    if len(set(names.values())) < len(specs):  # same file names in different directories
        names = {s: s for s in specs}
    width = max(len(n) for n in names.values()) + 2
    print(f"{'#':>2}  {'bot':<{width}} {'Elo':>6} {'95% interval':>15} {'win rate':>9} {'avg points':>11} {'games':>6}")
    ranked = sorted(specs, key=lambda s: -elo[s])
    for rank, s in enumerate(ranked, 1):
        st = summary["stats"][s]
        lo, hi = interval[s]
        print(f"{rank:>2}  {names[s]:<{width}} {elo[s]:>6.0f} {f'[{lo:.0f}, {hi:.0f}]':>15} "
              f"{100 * st['wins'] / st['games']:>8.1f}% {st['points'] / st['games']:>11.1f} {st['games']:>6}")

    print("\nHead to head (row's score against column, in %):")
    short = [f"#{i}" for i in range(1, len(ranked) + 1)]
    print(f"{'':>4}" + "".join(f"{c:>7}" for c in short))
    for i, a in enumerate(ranked):
        cells = []
        for b in ranked:
            s, n = summary["matrix"][a][b]
            cells.append("     -" if a == b or n == 0 else f"{100 * s / n:>6.1f}")
        print(f"{short[i]:>4} " + " ".join(cells))

    if args.out:
        with open(args.out, "w") as f:
            json.dump({
                "args": vars(args),
                "specs": specs,
                "anchor": {"bot": anchor, "rating": args.anchor_rating},
                "elo": elo,
                "interval": interval,
                "stats": summary["stats"],
                "games": games,
            }, f, indent=1)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
