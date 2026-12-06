# ps_bot

A bot for the board game Photosynthesis (Photosynthese).

## Layout

- `docs/RULES.md` — rules specification (single source of truth for the engine)
- `engine/` — fast C++20 game engine
- `bindings/` — Python bindings (module `ps_engine`, built with nanobind)
- `reference/` — slow, readable Python implementation of the rules, used to
  cross-check the engine
- `ui/` — local web UI (FastAPI server + static German frontend)
- `tools/arena.py` — plays many games between bots and reports win rates
- `tests/cpp/`, `tests/python/` — tests
- `bench/` — benchmarks

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cmake -S . -B build -G Ninja -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build
```

## Tests

```bash
ctest --test-dir build --output-on-failure
.venv/bin/python -m pytest tests/python reference
```

`tests/python/test_cross_check.py` plays random games in the C++ engine and the
Python reference in lockstep and compares legal moves and the full state after
every step. A debug build (`-DCMAKE_BUILD_TYPE=Debug`) additionally checks state
invariants after every action.

## Benchmark

```bash
./build/bench_random 2 100000   # players, games
```

## Bots

- **Random bot**: random legal actions.
- **MCTS** (`engine/include/ps/mcts.hpp`): Monte Carlo Tree Search over single
  actions, one value per player (max-n), random rollouts, tree reuse within a
  turn. About 40k simulations/s on one core.

- **Greedy** (`greedy:<heuristic>`): plays the action whose result the
  heuristic rates best.

Bot specs are documented in `tools/bots.py`, e.g. `random`, `greedy:basic`,
`mcts:1000`, `mcts:ms=50` (50 ms per decision), `mcts:ms=50:eval=basic:rounds=2`.

## Heuristics

Define your own in `heuristics/definitions.py`: weight tables over position
features (fast, usable in greedy and MCTS) or Python functions (greedy only).
Weights can change over the game: a number, a pair (round 1, round 18) or
keyframes like `{1: 0.8, 12: 0.8, 15: 0.0}`. Show a heuristic's weights per
round with `.venv/bin/python -m heuristics <name>`.
MCTS can use a heuristic for rollouts (`greedy=<p>`) and/or to score positions
after a few rounds instead of playing to the end (`rounds=<n>`).

## Evaluation: tournament with Elo

```bash
.venv/bin/python -m tools.tournament random greedy:basic mcts:ms=50 \
    mcts:ms=50:eval=basic:rounds=2 --games 100 --out results/run.json
```

Plays every pairing (or every group with `--players 3/4`), then prints Elo
ratings (Bradley-Terry fit, 95% bootstrap intervals), win rates, average points
and a head-to-head table. Ratings use a fixed reference, `mcts:1000` = 2000
(added automatically), so results of different tournaments are comparable; on
this scale the random bot is at about 1000. Games start with one random setup
tree per player, each opening played in every seat rotation (`--opening-moves`;
needed for deterministic bots like az). For 3-4 players with many bots,
`--tables N` draws N random mixed tables (each bot about equally often) instead
of all combinations. With `--out`, every game is saved right away and the same
command resumes an interrupted run. `tools/arena.py` is the quick version for
one matchup.

## AlphaZero

Self-play training of a transformer network with PUCT search (C++ search,
PyTorch network); one network for 2-4 players. Design, inputs and usage:
[docs/ALPHAZERO.md](docs/ALPHAZERO.md).

```bash
.venv/bin/pip install -r requirements-train.txt
.venv/bin/python -m alphazero.train --preset smoke --run runs/smoke
python -m alphazero.train --preset cluster --run runs/az1 --device cuda
.venv/bin/python -m tools.tournament az:runs/az1 mcts:ms=50 --games 100
```

Google Colab: `notebooks/colab_train.ipynb` ([open in Colab](https://colab.research.google.com/github/felixschlechte2/ps_bot/blob/main/notebooks/colab_train.ipynb), then Runtime → Run all).

## Web UI (German)

```bash
.venv/bin/python -m ui.server    # then open http://localhost:8000
```

Play against the MCTS or random bot, or let bots play each other (2–4 players),
with a bot analysis panel (candidate moves of the bot's last turn), undo,
save/load of games as JSON, a shadow overlay and a debug panel. All UI text is
in `ui/static/de.js`.

## Python usage

```python
import sys; sys.path.insert(0, "build")
import ps_engine

game = ps_engine.Game(num_players=2)
while game.phase != "game_over":
    action = game.legal_actions()[0]
    print(ps_engine.describe_action(action))
    game.apply(action)
print(game.final_scores(), game.winners())
```
