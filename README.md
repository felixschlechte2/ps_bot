# ps_bot

A bot for the board game Photosynthesis (Photosynthese), for 2 to 4 players.
It has a fast C++ game engine, classic bots (random, greedy, Monte Carlo Tree
Search), our own scoring function, and an AlphaZero network trained by
self-play. You can play against all of them in a web UI (in German).

**Report:** how the bots work, how the network was trained and how strong it
is: [Photosynthese bot report](https://claude.ai/artifact/BramwsPnQYD1BaLdZPY1Jp).
Its source is in `reports/photosynthese/`.

In short: after 33 GPU hours on a free Colab T4, the network beats every
classic bot at 2, 3 and 4 players.

## Contents

1. [Install](#1-install)
2. [Play against the bot](#2-play-against-the-bot)
3. [Let bots play each other](#3-let-bots-play-each-other)
4. [Use the trained network](#4-use-the-trained-network)
5. [Train your own network](#5-train-your-own-network)
6. [Write your own scoring function](#6-write-your-own-scoring-function)
7. [Tests and benchmark](#7-tests-and-benchmark)
8. [What is where](#8-what-is-where)

## 1. Install

You need Python 3.10 or newer, a C++20 compiler, CMake and Ninja.

On Ubuntu:

```bash
sudo apt install build-essential cmake ninja-build python3-venv
```

Then, in the repository folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cmake -S . -B build -G Ninja -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build
```

This builds the engine and its Python module `ps_engine` into `build/`. After
changes to the C++ code, run `cmake --build build` again.

For anything with the neural network (playing against it, training), also
install PyTorch. On a laptop without a GPU, the CPU version is enough:

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install tensorboard
```

On a machine with an NVIDIA GPU: `.venv/bin/pip install -r requirements-train.txt`.

## 2. Play against the bot

```bash
.venv/bin/python -m ui.server
```

Then open http://localhost:8000 in the browser.

- Choose 2 to 4 players and who sits in each seat: you, random, MCTS, or
  AlphaZero.
- AlphaZero needs a trained network (section 4) and PyTorch.
- The analysis panel shows which moves the bot considered on its last turn.
- You can undo moves, show the shadows, and save or load games as JSON.

All UI text is in `ui/static/de.js`.

## 3. Let bots play each other

A bot is written as a short text, a "spec":

| Spec | Bot |
|---|---|
| `random` | random legal moves |
| `greedy:basic` | plays the move that the scoring function `basic` rates best |
| `mcts:1000` | Monte Carlo Tree Search with 1,000 simulations per decision |
| `mcts:ms=50` | MCTS with 50 ms per decision |
| `mcts:3000:eval=v1:rounds=2` | MCTS whose rollouts stop after 2 rounds and score the position with v1 |
| `az:runs/az1:sims=200` | the AlphaZero network of run `az1` with 200 simulations per move |

All options are listed in `tools/bots.py`.

**Quick match** between two bots, with win rates:

```bash
.venv/bin/python -m tools.arena mcts:1000 mcts:3000:eval=v1:rounds=2 --games 100
```

**Tournament** with Elo ratings for any number of bots:

```bash
.venv/bin/python -m tools.tournament random greedy:basic mcts:ms=50 \
    mcts:ms=50:eval=basic:rounds=2 --games 100 --out results/run.json
```

It plays every pairing and prints:
- Elo ratings with 95% intervals
- win rates and average points
- a head-to-head table

Useful options:

| Option | Effect |
|---|---|
| `--players 3` or `4` | games with more players; every group of bots plays |
| `--tables N` | instead of every group: N random mixed tables, each bot about equally often (best for many bots) |
| `--out file.json` | saves the result and every game; if the run is interrupted, the same command continues where it stopped |
| `--anchor-rating 1500` | rating of the reference bot `mcts:1000` (default 2000; the report uses 1500) |
| `--workers 8` | number of processes |

Every game starts with a random setup tree per player. The same opening is
played with the bots in every seat, so a lucky start does not decide the result.

## 4. Use the trained network

The trained networks are not in git. They are attached to the GitHub release
`models-iter237`. To download them:

```bash
gh release download models-iter237 --repo felixschlechte2/ps_bot --dir runs/az1/checkpoints
```

Without the GitHub CLI, download the files on the
[release page](https://github.com/felixschlechte2/ps_bot/releases/tag/models-iter237)
and put them into `runs/az1/checkpoints/`.

- `latest.pt` is the newest network (iteration 237, with optimizer state for
  further training).
- `iter_00020.pt` … `iter_00220.pt` are snapshots.

The UI uses the newest `latest.pt` under `runs/`. In tournaments:

```bash
.venv/bin/python -m tools.tournament az:runs/az1:sims=200 mcts:3000:eval=v1:rounds=2 --games 20
```

A wildcard adds one bot per checkpoint, e.g. `az:runs/az1/checkpoints/iter_*.pt:sims=200`.

## 5. Train your own network

Details of the method, inputs, settings and log values are in
[docs/ALPHAZERO.md](docs/ALPHAZERO.md).

### On Google Colab (recommended, free GPU)

1. Open [the notebook in Colab](https://colab.research.google.com/github/felixschlechte2/ps_bot/blob/main/notebooks/colab_train.ipynb).
2. Choose Runtime → Change runtime type → T4 GPU.
3. Choose Runtime → Run all.

The notebook:
- builds the engine
- creates teacher games once
- trains with the `colab` preset
- saves everything in your Google Drive

Colab stops sessions after a few hours. Run all again and training continues
from the last checkpoint, with the same log. Single settings can be changed in
`EXTRA_ARGS` in the notebook's settings cell.

### On your own machine

```bash
# a few seconds, to check that everything works
.venv/bin/python -m alphazero.train --preset smoke --run runs/smoke

# teacher games (CPU), then training on a GPU
.venv/bin/python -m alphazero.bootstrap --games 10000 --out runs/teacher.npz
.venv/bin/python -m alphazero.train --preset cluster --run runs/az1 --device cuda \
    --init-data runs/teacher.npz --pretrain-steps 3000
```

- Starting the same command again resumes the run.
- Progress goes to `runs/<name>/log.jsonl` and TensorBoard (`runs/<name>/tensorboard`).
- A CPU is enough to check that learning starts, but not for a strong network.

### Snapshot tournament after training

Rate all snapshots of a run against the classic bots, for 2, 3 and 4 players:

```bash
N="az:runs/az1/checkpoints/iter_*.pt:sims=200"
B="random mcts:5000 mcts:3000:eval=v1:rounds=2 mcts:20000:eval=v1:rounds=2"
.venv/bin/python -m tools.tournament "$N" $B --players 2 --games 10 --out results/snap_2p.json
.venv/bin/python -m tools.tournament "$N" $B --players 3 --tables 150 --out results/snap_3p.json
.venv/bin/python -m tools.tournament "$N" $B --players 4 --tables 84 --out results/snap_4p.json
```

With 7 snapshots this takes about 7 hours on a laptop. To refresh the
report's numbers afterwards:

```bash
.venv/bin/python reports/photosynthese/build_data.py
```

## 6. Write your own scoring function

Scoring functions ("heuristics") live in `heuristics/definitions.py`. A
heuristic is a table of weights for position features such as tokens, light,
or trees on the board. A weight can change over the game:
- a fixed number
- a pair (round 1, round 18)
- keyframes like `{1: 0.8, 12: 0.8, 15: 0.0}`

Add an entry to `HEURISTICS` and use it right away:

```bash
.venv/bin/python -m heuristics v1                     # weights per round
.venv/bin/python -m tools.arena greedy:v1 greedy:basic --games 200
.venv/bin/python -m tools.tournament mcts:3000:eval=my_idea:rounds=2 mcts:3000:eval=v1:rounds=2 --games 100
```

The docstring at the top of `heuristics/definitions.py` lists all features. Our
function v1 is explained in tab 2 of the report.

## 7. Tests and benchmark

```bash
ctest --test-dir build --output-on-failure
.venv/bin/python -m pytest tests/python reference
```

- `tests/python/test_cross_check.py` plays random games in the C++ engine and
  in a slow Python reference implementation side by side. After every step it
  compares the legal moves and the full state.
- A debug build (`-DCMAKE_BUILD_TYPE=Debug`) also checks the state for
  consistency after every action.

Engine speed:

```bash
./build/bench_random 2 100000   # players, games
```

## 8. What is where

| Path | Contents |
|---|---|
| `docs/RULES.md` | rules specification, the single source of truth for the engine |
| `engine/` | C++20 engine: rules, features, MCTS, AlphaZero search and encoding |
| `bindings/` | Python module `ps_engine` (nanobind) |
| `reference/` | slow, readable Python version of the rules, to cross-check the engine |
| `heuristics/` | scoring functions |
| `alphazero/` | network, self-play, training, teacher games |
| `tools/` | `bots.py` (bot specs), `arena.py`, `tournament.py` |
| `ui/` | web UI: FastAPI server and German frontend |
| `notebooks/colab_train.ipynb` | training on Google Colab |
| `reports/photosynthese/` | source of the report page and the script that fills in its data |
| `tests/`, `bench/` | tests and benchmarks |

Using the engine from Python:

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
