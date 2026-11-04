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

Measure bots against each other (seats rotate, games run in parallel):

```bash
.venv/bin/python -m tools.arena random mcts:1000 --games 200
.venv/bin/python -m tools.arena mcts:1000 mcts:5000 --games 200
.venv/bin/python -m tools.arena mcts:1000 mcts:1000:exploration=0.5 --games 200
```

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
