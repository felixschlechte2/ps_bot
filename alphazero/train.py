"""AlphaZero training loop: self-play -> replay buffer -> training -> checkpoint,
with periodic evaluation against the fixed reference mcts:1000 (Elo 2000).

Examples (from the repository root):
    .venv/bin/python -m alphazero.train --preset smoke --run runs/smoke
    .venv/bin/python -m alphazero.train --preset local --run runs/local
    python -m alphazero.train --preset cluster --run runs/az1 --device cuda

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
    Evaluator, ModelConfig, PsNet, count_parameters, load_checkpoint, policy_loss, save_checkpoint,
    score_loss, value_loss,
)
from alphazero.replay import ReplayBuffer  # noqa: E402
from alphazero.selfplay import BatchBuffers, play_games  # noqa: E402

PRESETS = {
    # Seconds: checks that everything runs end to end.
    "smoke": dict(d_model=64, layers=2, heads=4, ff=128, parallel_games=16, simulations=24,
                  games_per_iteration=8, iterations=2, batch_size=128, buffer_size=20_000,
                  min_buffer=200, eval_every=0, eval_games=0),
    # Laptop CPU: slow, but enough to see learning start.
    "local": dict(d_model=128, layers=4, heads=8, ff=512, parallel_games=128, simulations=64,
                  games_per_iteration=64, iterations=1000, batch_size=256, buffer_size=200_000,
                  min_buffer=5_000, eval_every=10, eval_games=40),
    # GPU cluster.
    "cluster": dict(d_model=256, layers=8, heads=8, ff=1024, parallel_games=1024, simulations=200,
                    games_per_iteration=512, iterations=100_000, batch_size=1024,
                    buffer_size=2_000_000, min_buffer=50_000, eval_every=10, eval_games=100),
}

DEFAULTS = dict(
    plant_dim=64, dropout=0.0, player_counts="2", revolutions=3, leaves_per_game=1,
    temperature_moves=30, temperature=1.0, c_puct=1.25, fpu_reduction=0.1,
    dirichlet_alpha_total=10.0, dirichlet_eps=0.25, lr=1e-3, weight_decay=1e-4, warmup_steps=500,
    sample_reuse=4.0, score_weight=0.25, grad_clip=1.0, eval_simulations=200, save_buffer_every=10,
    seed=1,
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
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def log(run: str, record: dict) -> None:
    with open(os.path.join(run, "log.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")


def evaluate(checkpoint: str, games: int, simulations: int, seed: int) -> dict:
    """Plays the network against the reference mcts:1000; returns win rate and Elo."""
    import multiprocessing as mp
    from tools import tournament

    spec = f"az:{checkpoint}:sims={simulations}"
    specs = [spec, tournament.REFERENCE_BOT]
    jobs = tournament.make_jobs(specs, 2, games, seed, 3)
    with mp.get_context("forkserver").Pool(min(os.cpu_count() or 1, 12)) as pool:
        results = list(pool.imap_unordered(tournament.play_game, jobs))
    elo = tournament.fit_elo(specs, results, tournament.REFERENCE_BOT, tournament.REFERENCE_RATING)
    wins = sum(1.0 / len(g["winners"]) for g in results
               if any(g["seats"][i] == spec for i in g["winners"]))
    return {"eval_games": len(results), "eval_win_rate": wins / len(results), "eval_elo": elo[spec]}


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

    pool = ps_engine.SelfPlayPool(
        parallel_games=args.parallel_games, player_counts=args.player_counts, revolutions=args.revolutions,
        temperature_moves=args.temperature_moves, temperature=args.temperature,
        leaves_per_game=args.leaves_per_game, simulations=args.simulations, c_puct=args.c_puct,
        fpu_reduction=args.fpu_reduction, dirichlet_alpha_total=args.dirichlet_alpha_total,
        dirichlet_eps=args.dirichlet_eps, seed=args.seed + 7919 * iteration,
    )
    buffers = BatchBuffers(args.parallel_games * args.leaves_per_game)
    print(f"model {count_parameters(model) / 1e6:.2f}M parameters on {device}; "
          f"{args.parallel_games} parallel games, {args.simulations} simulations")

    amp = device.type == "cuda"
    while iteration < args.iterations:
        iteration += 1
        t0 = time.time()
        model.eval()
        samples = play_games(pool, evaluator, args.games_per_iteration, buffers)
        new = buffer.add(samples)
        t_play = time.time() - t0

        losses = {"policy": 0.0, "value": 0.0, "score": 0.0}
        steps = 0
        if buffer.size >= args.min_buffer:
            model.train()
            steps = max(1, math.ceil(new * args.sample_reuse / args.batch_size))
            for _ in range(steps):
                step += 1
                lr = args.lr * min(1.0, step / max(1, args.warmup_steps))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                batch = buffer.sample(args.batch_size, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    policy, win_logits, score = train_model(batch["cells"], batch["players"], batch["glob"],
                                                            batch["mask"])
                lp = policy_loss(policy, batch["policy"])
                lv = value_loss(win_logits, batch["win"], batch["mask"])
                ls = score_loss(score, batch["score"], batch["mask"])
                loss = lp + lv + args.score_weight * ls
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                losses["policy"] += lp.item()
                losses["value"] += lv.item()
                losses["score"] += ls.item()
            losses = {k: v / steps for k, v in losses.items()}
        t_train = time.time() - t0 - t_play

        save_checkpoint(latest, model, optimizer, iteration=iteration, step=step)
        record = {
            "iteration": iteration, "step": step, "time": time.time(), "games": pool.games_finished,
            "new_positions": new, "buffer": buffer.size, "train_steps": steps,
            "selfplay_s": round(t_play, 1), "train_s": round(t_train, 1),
            "positions_per_game": round(new / max(1, args.games_per_iteration), 1),
            "mean_winner_score": float(np.mean(np.max(samples["score"], axis=1))) if new else 0.0,
            **{f"loss_{k}": round(v, 4) for k, v in losses.items()},
        }
        if args.eval_every and args.eval_games and iteration % args.eval_every == 0:
            snapshot = os.path.join(args.run, "checkpoints", f"iter_{iteration:05d}.pt")
            save_checkpoint(snapshot, model, iteration=iteration, step=step)
            record.update(evaluate(snapshot, args.eval_games, args.eval_simulations, args.seed + iteration))
        if args.save_buffer_every and iteration % args.save_buffer_every == 0:
            buffer.save(buffer_path)
        log(args.run, record)
        print(" ".join(f"{k}={v}" for k, v in record.items() if k != "time"), flush=True)

    buffer.save(buffer_path)


if __name__ == "__main__":
    main()
