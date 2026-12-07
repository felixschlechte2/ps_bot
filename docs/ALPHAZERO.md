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
  so the network can tell the situations apart. Self-play and teacher games
  mix 2, 3 and 4 players by default (`--player-counts`).
- Evaluation is done per player count: with n players the network takes one
  (rotating) seat against n - 1 copies of an opponent. Opponents: the fixed
  reference `mcts:1000` (Elo on the common scale, `eval_2p_elo`, ...) and
  MCTS with the scoring function v1 (`mcts:3000:eval=v1:rounds=2`, Elo
  difference `eval_2p_v1_elo_diff`, ...; > 0 means the network is stronger).
  More opponents: `--eval-opponents "v1=...,basic=mcts:3000:eval=basic:rounds=2"`.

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

## Efficiency tricks

| Trick | Setting | Effect |
|---|---|---|
| Warm start with teacher games of MCTS + v1 (`alphazero/bootstrap.py`, default teacher `mcts:3000:eval=v1:rounds=2`) | `--init-data`, `--pretrain-steps` | the first network already plays like the teacher; skips the random phase |
| Playout cap randomization (KataGo) | `--full-search-prob 0.25`, `--simulations`, `--fast-simulations` | only full searches become training samples; fast searches play the other moves (~1.5-2x more learning per GPU hour) |
| Search values in the value target | `--q-weight 0.3` | target = 0.7 x game result + 0.3 x search win chances; less noise than results alone |
| Pipelining with two self-play pools | `--pipeline auto` (on for GPUs) | the CPU prepares one batch while the GPU evaluates the other |
| Mixed precision | automatic | bf16 where supported, fp16 with loss scaling on older GPUs (T4) |
| Canonical sun rotation, tree reuse, forced moves without search | always | see above |

Not used: mirror images as augmentation (a mirrored board makes the sun run
backwards, so it is not a symmetry of the game) and Gumbel AlphaZero (its gain
at very few simulations overlaps with playout cap randomization).

## Training (`alphazero/train.py`)

Per iteration: self-play until `games_per_iteration` games finished -> add the
positions to the replay buffer (raw 120-byte states; encoded when sampled) ->
train `new_positions * sample_reuse / batch_size` steps (AdamW, warmup,
gradient clipping, bf16 autocast on GPU) -> save `checkpoints/latest.pt` ->
every `eval_every` iterations save `checkpoints/iter_XXXXX.pt` and play
`eval_games` per player count against `mcts:1000`, MCTS + v1 and the previous
snapshot, and log Elo (on the training device by default, `--eval-device`).
Once the network beats the fixed opponents in every game their Elo hits a
ceiling; the sum of the Elo differences between consecutive snapshots
(`eval_{n}p_progress_elo`) keeps measuring progress (`--eval-previous 0` turns
these games off). `--eval-prev-games 40` plays more games against the previous
snapshot (less noise), `--eval-fixed-every 5` plays mcts:1000 and MCTS + v1
only at every 5th evaluation (and whenever there is no previous snapshot).

Every evaluation game starts with one random setup tree per player, and each
opening is played with the network in every seat (game counts are rounded up
to a multiple of the player count, e.g. 40 -> 42 at 3 players). The game has no
chance elements and the search plays deterministically, so without random
openings network vs previous snapshot would only repeat n different games
(logs up to commit c2376b2: those `prev` results and the progress Elo are not
meaningful). `tools/tournament.py` and `tools/arena.py` do the same by default
(`--opening-moves`).

Loss = policy cross-entropy (targets: root visit distribution)
+ value cross-entropy (targets: final win shares per seat)
+ `score_weight` x score MSE.

### Running

```bash
.venv/bin/pip install -r requirements-train.txt   # see the file for CPU vs GPU
.venv/bin/python -m alphazero.train --preset smoke --run runs/smoke   # seconds
# teacher games (CPU, all cores; ~25,000 games/hour on 12 cores)
.venv/bin/python -m alphazero.bootstrap --games 10000 --out runs/teacher.npz
python -m alphazero.train --preset cluster --run runs/az1 --device cuda \
    --init-data runs/teacher.npz --pretrain-steps 3000
```

**Google Colab:** `notebooks/colab_train.ipynb` builds the engine, creates or
loads the teacher data and trains with checkpoints in Google Drive; rerunning
the notebook after a disconnect resumes the run. Open it from GitHub
(https://colab.research.google.com/github/felixschlechte2/ps_bot/blob/main/notebooks/colab_train.ipynb)
and use Runtime -> Run all. Its settings are the `colab` preset in
`alphazero/train.py` (the notebook pulls the repository on every run), single
values can be overridden with `EXTRA_ARGS` in the notebook.

Any preset value can be overridden, e.g. `--simulations 400 --player-counts 2,3,4`.
Starting again with the same `--run` resumes from the latest checkpoint and the
saved replay buffer (important for cluster jobs with time limits). The buffer
size can be changed on a restart: a smaller `--buffer-size` keeps the newest
positions. A smaller buffer replaces the teacher data and old self-play games
sooner; about 50 iterations of new positions is a good window.

### Monitoring

`<run>/log.jsonl` gets one line per iteration (plus a `start` line with git
commit, versions and GPU at every (re)start); the same values go to TensorBoard
(`<run>/tensorboard`) if it is installed. The Colab notebook plots them.

| Group | Values |
|---|---|
| Progress | `games_total`, `positions_total` (survive restarts), `games`, `new_positions`, `buffer`, `train_steps` |
| Throughput | `games_per_s`, `evals_per_s` (network evaluations), `selfplay_s`, `train_s`, `eval_s`, `iteration_s`, `full_search_share` |
| Training | `loss_policy`, `loss_value`, `loss_score`, `grad_norm` (before clipping), `skipped_steps` (fp16 overflow, normal now and then), `lr` |
| Prediction quality on the newest positions (not trained on yet) | `val_policy_top1` (network's top move = search's top move), `val_policy_kl` (policy loss minus target entropy; 0 = perfect), `val_target_entropy`, `val_value_accuracy` (winner predicted, games with one winner), `val_value_brier`, `val_score_error` (points) |
| Self-play games per player count n | `selfplay_{n}p_games`, `_decisions`, `_winner_score`, `_loser_score`, `_margin` (winner minus second), `_start_player_wins` (fair share 1/n), `_shared_wins` |
| Evaluation per player count n | vs mcts:1000: `eval_{n}p_games`, `_win_rate` (fair share 1/n), `_elo` with 95% interval `_elo_low` / `_elo_high` (mcts:1000 = 2000), `_points`; vs MCTS + v1: `eval_{n}p_v1_win_rate`, `_elo_diff` with `_elo_diff_low` / `_elo_diff_high`, `_points`; vs the previous snapshot (`eval_prev_iteration`): `eval_{n}p_prev_win_rate`, `_elo_diff`, ...; `eval_{n}p_progress_elo` (sum of those differences since the first snapshot) |

`config.json` stores all settings, the model size and the run metadata.

### Using a trained network

```bash
.venv/bin/python -m tools.tournament az:runs/az1:sims=200 mcts:ms=50:eval=v1:rounds=2 --games 100
```

Snapshot tournament: all evaluation snapshots of a run (a wildcard in the
checkpoint path adds one bot per file) against the classic bots, with mixed
tables for 3 and 4 players. Every game is saved to `<out>.games.jsonl`; after
an interruption the same command continues where it stopped.

```bash
B="random mcts:5000 mcts:3000:eval=v1:rounds=2 mcts:20000:eval=v1:rounds=2"  # + mcts:1000 (added)
N="az:runs/az1/checkpoints/iter_*.pt:sims=200"
.venv/bin/python -m tools.tournament "$N" $B --players 2 --games 10 --out results/snap_2p.json
.venv/bin/python -m tools.tournament "$N" $B --players 3 --tables 135 --out results/snap_3p.json
.venv/bin/python -m tools.tournament "$N" $B --players 4 --tables 75 --out results/snap_4p.json
```

On a 12-thread laptop CPU a network at 200 simulations makes about 4 moves per
second in total (12 processes, ~4.5 GB RAM with 6 networks).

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

- Policy target pruning (KataGo).
- Multi-threaded `prepare()` for very large batches; several self-play
  processes per GPU.
