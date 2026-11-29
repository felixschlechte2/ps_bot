"""AlphaZero training loop: self-play -> replay buffer -> training -> checkpoint,
with periodic evaluation against the fixed reference mcts:1000 (Elo 2000).

Examples (from the repository root):
    .venv/bin/python -m alphazero.train --preset smoke --run runs/smoke
    .venv/bin/python -m alphazero.train --preset local --run runs/local
    python -m alphazero.train --preset cluster --run runs/az1 --device cuda

Warm start with teacher games (alphazero/bootstrap.py):
    python -m alphazero.train --preset cluster --run runs/az1 \
        --init-data runs/teacher_2p.npz --pretrain-steps 3000

Runs resume automatically: starting again with the same --run continues from
its latest checkpoint (and replay buffer, if saved). Command line options
override the preset. Progress goes to <run>/log.jsonl and stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import alphazero  # noqa: E402
import ps_engine  # noqa: E402
from alphazero.model import (  # noqa: E402
    Evaluator, ModelConfig, PsNet, amp_dtype, count_parameters, load_checkpoint, policy_loss, save_checkpoint,
    score_loss, value_loss,
)
from alphazero.replay import ReplayBuffer  # noqa: E402
from alphazero.bootstrap import load_samples  # noqa: E402
from alphazero.selfplay import BatchBuffers, play_games, play_games_pipelined  # noqa: E402

PRESETS = {
    # Seconds: checks that everything runs end to end.
    "smoke": dict(d_model=64, layers=2, heads=4, ff=128, parallel_games=16, simulations=24, fast_simulations=8,
                  games_per_iteration=8, iterations=2, batch_size=128, buffer_size=20_000,
                  min_buffer=200, eval_every=0, eval_games=0),
    # Laptop CPU: slow, but enough to see learning start.
    "local": dict(d_model=128, layers=4, heads=8, ff=512, parallel_games=128, simulations=128, fast_simulations=32,
                  games_per_iteration=64, iterations=1000, batch_size=256, buffer_size=200_000,
                  min_buffer=5_000, eval_every=10, eval_games=40),
    # GPU cluster.
    "cluster": dict(d_model=256, layers=8, heads=8, ff=1024, parallel_games=1024, simulations=400, fast_simulations=64,
                    games_per_iteration=512, iterations=100_000, batch_size=1024,
                    buffer_size=2_000_000, min_buffer=50_000, eval_every=10, eval_games=100),
}

DEFAULTS = dict(
    plant_dim=64, dropout=0.0, player_counts="2,3,4", eval_player_counts="", revolutions=3, leaves_per_game=1,
    temperature_moves=30, temperature=1.0, c_puct=1.25, fpu_reduction=0.1,
    dirichlet_alpha_total=10.0, dirichlet_eps=0.25, lr=1e-3, weight_decay=1e-4, warmup_steps=500,
    sample_reuse=4.0, score_weight=0.25, grad_clip=1.0, eval_simulations=200, eval_device="auto",
    save_buffer_every=10,
    seed=1,
    # Efficiency tricks (docs/ALPHAZERO.md):
    full_search_prob=0.25,  # playout cap randomization: share of full searches (training samples)
    q_weight=0.3,           # value target = (1 - q) * game result + q * search win chances
    pipeline="auto",        # two self-play pools so CPU and GPU work overlap (auto: on for GPUs)
    init_data="",           # warm start: teacher games from alphazero.bootstrap (new runs only)
    pretrain_steps=0,       # training steps on the warm-start data before the first self-play
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run directory (created or resumed)")
    p.add_argument("--preset", choices=PRESETS, default="local")
    p.add_argument("--device", default="auto", help="cpu, cuda, cuda:1, ... (auto: cuda if available)")
    p.add_argument("--compile", action="store_true", help="torch.compile the model")
    for key, value in {**PRESETS["local"], **DEFAULTS}.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=None)
    args = p.parse_args()
    merged = {**DEFAULTS, **PRESETS[args.preset]}
    for key in merged:
        if getattr(args, key) is None:
            setattr(args, key, merged[key])
    args.player_counts = [int(x) for x in str(args.player_counts).split(",")]
    # Evaluate the player counts that are trained unless set otherwise.
    args.eval_player_counts = ([int(x) for x in str(args.eval_player_counts).split(",")]
                               if args.eval_player_counts else list(args.player_counts))
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.eval_device == "auto":  # evaluate where we train (a GPU if training on one)
        args.eval_device = args.device
    if args.pipeline == "auto":
        args.pipeline = "on" if args.device.startswith("cuda") else "off"
    return args


def log(run: str, record: dict) -> None:
    with open(os.path.join(run, "log.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")


def evaluate(checkpoint: str, games: int, simulations: int, seed: int, player_counts: list[int],
             device: str = "cpu") -> dict:
    """Plays the network against the reference mcts:1000: with n players, one
    network seat (rotating) and n - 1 reference seats. Returns win rate and Elo
    (reference = 2000, from the network's results against the reference seats)
    per player count. A win rate of 1/n is the fair share."""
    import multiprocessing as mp
    from tools import tournament

    spec = f"az:{checkpoint}:sims={simulations}:device={device}"
    ref = tournament.REFERENCE_BOT
    jobs = []
    for n in player_counts:
        for g in range(games):
            seats = [ref] * n
            seats[g % n] = spec
            jobs.append((seats, seed * 1_000_003 + 1000 * n + g, 3))
    with mp.get_context("forkserver").Pool(min(os.cpu_count() or 1, 12)) as pool:
        results = list(pool.imap_unordered(tournament.play_game, jobs))
    record = {}
    for n in player_counts:
        games_n = [g for g in results if len(g["seats"]) == n]
        elo = tournament.fit_elo([spec, ref], games_n, ref, tournament.REFERENCE_RATING)
        wins = sum(1.0 / len(g["winners"]) for g in games_n if any(g["seats"][i] == spec for i in g["winners"]))
        record[f"eval_{n}p_games"] = len(games_n)
        record[f"eval_{n}p_win_rate"] = round(wins / len(games_n), 3)
        record[f"eval_{n}p_elo"] = round(elo[spec])
    return record


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.join(args.run, "checkpoints"), exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    latest = os.path.join(args.run, "checkpoints", "latest.pt")
    buffer_path = os.path.join(args.run, "replay.npz")

    model_config = ModelConfig(d_model=args.d_model, layers=args.layers, heads=args.heads, ff=args.ff,
                               plant_dim=args.plant_dim, dropout=args.dropout)
    iteration, step = 0, 0
    new_run = not os.path.exists(latest)
    if os.path.exists(latest):
        model, data = load_checkpoint(latest, args.device)
        iteration, step = data.get("iteration", 0), data.get("step", 0)
        print(f"resuming {args.run} at iteration {iteration}")
    else:
        model = PsNet(model_config).to(device)
        with open(os.path.join(args.run, "config.json"), "w") as f:
            json.dump({**vars(args), "model_config": asdict(model_config)}, f, indent=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if os.path.exists(latest) and "optimizer" in data:
        optimizer.load_state_dict(data["optimizer"])
    train_model = torch.compile(model) if args.compile else model
    evaluator = Evaluator(model, device)

    buffer = ReplayBuffer(args.buffer_size, seed=args.seed)
    if os.path.exists(buffer_path):
        buffer.load(buffer_path)
        print(f"loaded replay buffer with {buffer.size} positions")
    elif new_run and args.init_data:
        print(f"warm start: {buffer.add(load_samples(args.init_data))} teacher positions from {args.init_data}")

    dtype = amp_dtype(device)
    # fp16 needs loss scaling against underflow; bf16 and fp32 do not.
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    def train_steps(count: int) -> dict:
        nonlocal step
        model.train()
        totals = {"policy": 0.0, "value": 0.0, "score": 0.0}
        for _ in range(count):
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = args.lr * min(1.0, step / max(1, args.warmup_steps))
            batch = buffer.sample(args.batch_size, device, q_weight=args.q_weight)
            with torch.autocast(device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
                policy, win_logits, score = train_model(batch["cells"], batch["players"], batch["glob"],
                                                        batch["mask"])
            lp = policy_loss(policy, batch["policy"])
            lv = value_loss(win_logits, batch["win"], batch["mask"])
            ls = score_loss(score, batch["score"], batch["mask"])
            loss = lp + lv + args.score_weight * ls
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            totals["policy"] += lp.item()
            totals["value"] += lv.item()
            totals["score"] += ls.item()
        return {k: v / max(1, count) for k, v in totals.items()}

    if new_run and args.init_data and args.pretrain_steps:
        t = time.time()
        pre = train_steps(args.pretrain_steps)
        save_checkpoint(latest, model, optimizer, iteration=0, step=step)
        record = {"iteration": 0, "step": step, "time": time.time(), "pretrain_steps": args.pretrain_steps,
                  "train_s": round(time.time() - t, 1), **{f"loss_{k}": round(v, 4) for k, v in pre.items()}}
        log(args.run, record)
        print("pretraining on teacher data:", " ".join(f"{k}={v}" for k, v in record.items() if k != "time"))

    n_pools = 2 if args.pipeline == "on" else 1
    pools = [ps_engine.SelfPlayPool(
        parallel_games=max(1, args.parallel_games // n_pools), player_counts=args.player_counts,
        revolutions=args.revolutions, temperature_moves=args.temperature_moves, temperature=args.temperature,
        leaves_per_game=args.leaves_per_game, simulations=args.simulations, c_puct=args.c_puct,
        fpu_reduction=args.fpu_reduction, dirichlet_alpha_total=args.dirichlet_alpha_total,
        dirichlet_eps=args.dirichlet_eps, seed=args.seed + 7919 * iteration + 104729 * i,
        full_search_prob=args.full_search_prob, fast_simulations=args.fast_simulations,
    ) for i in range(n_pools)]
    buffers = [BatchBuffers(max(1, args.parallel_games // n_pools) * args.leaves_per_game) for _ in pools]
    print(f"model {count_parameters(model) / 1e6:.2f}M parameters on {device}; {args.parallel_games} parallel "
          f"games in {n_pools} pool(s); simulations {args.simulations} (full, {args.full_search_prob:.0%}) / "
          f"{args.fast_simulations} (fast)")

    while iteration < args.iterations:
        iteration += 1
        t0 = time.time()
        model.eval()
        if n_pools == 2:
            samples = play_games_pipelined(pools, evaluator, args.games_per_iteration, buffers)
        else:
            samples = play_games(pools[0], evaluator, args.games_per_iteration, buffers[0])
        new = buffer.add(samples)
        t_play = time.time() - t0

        losses = {"policy": 0.0, "value": 0.0, "score": 0.0}
        steps = 0
        if buffer.size >= args.min_buffer:
            steps = max(1, math.ceil(new * args.sample_reuse / args.batch_size))
            losses = train_steps(steps)
        t_train = time.time() - t0 - t_play

        save_checkpoint(latest, model, optimizer, iteration=iteration, step=step)
        record = {
            "iteration": iteration, "step": step, "time": time.time(),
            "games": sum(pool.games_finished for pool in pools),
            "new_positions": new, "buffer": buffer.size, "train_steps": steps,
            "selfplay_s": round(t_play, 1), "train_s": round(t_train, 1),
            "positions_per_game": round(new / max(1, args.games_per_iteration), 1),
            "decisions": sum(pool.decisions for pool in pools),
            "mean_winner_score": float(np.mean(np.max(samples["score"], axis=1))) if new else 0.0,
            **{f"loss_{k}": round(v, 4) for k, v in losses.items()},
        }
        if args.eval_every and args.eval_games and iteration % args.eval_every == 0:
            snapshot = os.path.join(args.run, "checkpoints", f"iter_{iteration:05d}.pt")
            save_checkpoint(snapshot, model, iteration=iteration, step=step)
            record.update(evaluate(snapshot, args.eval_games, args.eval_simulations, args.seed + iteration,
                                   args.eval_player_counts, args.eval_device))
        if args.save_buffer_every and iteration % args.save_buffer_every == 0:
            buffer.save(buffer_path)
        log(args.run, record)
        print(" ".join(f"{k}={v}" for k, v in record.items() if k != "time"), flush=True)

    buffer.save(buffer_path)


if __name__ == "__main__":
    main()
