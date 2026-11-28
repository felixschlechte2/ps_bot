# AlphaZero for Photosynthesis

Self-play reinforcement learning with a transformer network and PUCT search,
following AlphaZero. Code: `engine/include/ps/encode.hpp`, `engine/include/ps/az.hpp`
(C++), `alphazero/` (Python), tests in `tests/cpp/test_az.cpp` and
`tests/python/test_alphazero.py`.

## Overview

```
          +------------------- SelfPlayPool (C++) -------------------+
          |  N games in parallel, each with its own PUCT search tree |
          |  prepare(): play finished moves, collect leaf positions  |
          +-----------------------------+----------------------------+
                                        | encoded leaf positions (batch)
                                        v
                          Transformer network (PyTorch, GPU)
                                        | policy logits + win chances
                                        v
          deliver(): expand leaves, back up values ... repeat
                                        |
                       finished games -> training samples
                                        v
             ReplayBuffer -> training (policy + value + score loss)
                                        v
                 checkpoint -> evaluation vs mcts:1000 (Elo 2000)
```

## Varying number of players (2-4)

- One network for all player counts. Every position is encoded from the
  point of view of the player to move: **relative seat 0** is that player,
  seats 1..3 are the following players in turn order.
- Seats of absent players are **masked**: their tokens are ignored by the
  transformer (key padding mask) and they get no win chance.
- The value head outputs one logit per seat; a **softmax over the present
  seats** gives win chances that sum to 1. The search keeps one value per
  player and each player maximizes their own (max-n), as in the plain MCTS.
- Player count, number of rounds and the remaining scoring tokens are inputs,
  so the network can tell the situations apart. `--player-counts 2,3,4` mixes
  player counts in self-play; the default trains 2-player games.

## Canonical frame

The board has 6-fold rotational symmetry that only the sun breaks. Positions
are rotated so that the sun is always at position 0; policies (network output
and training targets) use the same rotated action numbering. The network only
has to learn one sun direction. `tests/cpp/test_az.cpp` checks that a rotated
position has exactly the rotated legal actions and an identical encoding.

## Inputs (everything the engine knows)

**Board spaces** (37 tokens, 33 features each, canonical order):
piece one-hot (empty / seed, small, medium, large x relative owner seat),
soil leaves one-hot, used this turn, shadow height for all 6 sun positions
(current and the next five), axial coordinates, size, own piece.

**Player seats** (4 tokens, 45 features each): present, light, light end points,
tokens, available pieces and player board per size, next buy prices, turn
finished this round, first player, position in this round's order, all 25
heuristic features (`engine/include/ps/features.hpp`, normalized), current final score.

**Game** (1 token, 19 features): phase, round, rounds left, number of rounds,
player count, advanced shadow rule, turns done this round, remaining tokens and
top token value per pile, position of the sun within the revolution.

## Network (`alphazero/model.py`)

- Linear projections per token type, learned position embedding per space and
  per seat, pre-norm transformer encoder (GELU), final layer norm.
- **Policy** (1485 logits, same layout as the engine): end turn from the game
  token, buy from seat 0, setup/grow/harvest per space, plant(source, target)
  as a scaled dot product of source and target projections of the space tokens.
- **Value**: win logit per seat, softmax over present seats.
- **Score** (auxiliary): final score per seat / 100.
- Sizes: `local` preset 128 x 4 layers (~0.9M parameters), `cluster` preset
  256 x 8 layers (~6.5M parameters).

## Search (`AzSearch`, `SelfPlayPool`)

- PUCT: `Q + c_puct * P * sqrt(N_parent) / (1 + N)`, Q = mean win chance of the
  player to move, first-play urgency = parent value - `fpu_reduction`.
- Virtual loss: visits are counted when a leaf is selected, values added when
  the network has evaluated it, so several leaves per tree can be batched.
- Root Dirichlet noise in self-play (`alpha = 10 / legal actions`, weight 0.25).
- Forced moves (only one legal action) are played without search and without
  training sample. The subtree of the played action is reused.
- Moves are sampled proportionally to visits for the first `temperature_moves`
  decisions of a game, then the most visited action is played.

## Training (`alphazero/train.py`)

Per iteration: self-play until `games_per_iteration` games finished -> add the
positions to the replay buffer (raw 120-byte states; encoded when sampled) ->
train `new_positions * sample_reuse / batch_size` steps (AdamW, warmup,
gradient clipping, bf16 autocast on GPU) -> save `checkpoints/latest.pt` ->
every `eval_every` iterations play `eval_games` against `mcts:1000` and log Elo.

Loss = policy cross-entropy (targets: root visit distribution)
+ value cross-entropy (targets: final win shares per seat)
+ `score_weight` x score MSE.

### Running

```bash
.venv/bin/pip install -r requirements-train.txt   # see the file for CPU vs GPU
.venv/bin/python -m alphazero.train --preset smoke --run runs/smoke   # seconds
.venv/bin/python -m alphazero.train --preset local --run runs/local   # laptop
python -m alphazero.train --preset cluster --run runs/az1 --device cuda
```

Any preset value can be overridden, e.g. `--simulations 400 --player-counts 2,3,4`.
Starting again with the same `--run` resumes from the latest checkpoint and the
saved replay buffer (important for cluster jobs with time limits).

Monitoring: `<run>/log.jsonl` has one line per iteration (losses, positions,
self-play/training time, evaluation win rate and Elo).

### Using a trained network

```bash
.venv/bin/python -m tools.tournament az:runs/az1:sims=200 mcts:ms=50:eval=v1:rounds=2 --games 100
```

In the UI choose "AlphaZero" as a seat; it uses the newest checkpoint under
`runs/` (setting `az_checkpoint`) with the configured number of simulations.

## Throughput (measured)

- Laptop CPU, 1.3M-parameter network: ~1,750 positions/s, so the `local`
  preset finishes only a few games per minute. Useful to verify learning
  starts, not for a strong agent.
- The C++ side (search + encoding + backup) needs 3.8 ms per batch of 1024
  positions (~270,000 positions/s, 200 simulations, one thread); on a GPU the
  network is expected to be the bottleneck.

## Possible improvements

- Warm start: train the first network on games of MCTS + `v1` to skip the
  random beginning.
- Playout cap randomization and policy target pruning (KataGo).
- Reflection symmetry as data augmentation (the reflection along the sun axis
  keeps the sun position).
- Multi-threaded `prepare()` for very large batches; several self-play
  processes per GPU.
