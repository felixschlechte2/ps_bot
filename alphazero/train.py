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
import glob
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
from alphazero.metrics import TensorBoard, game_stats, join_records, prediction_metrics, run_metadata  # noqa: E402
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
    # One Colab GPU (e.g. T4), used by notebooks/colab_train.ipynb. Colab
    # settings belong here: the notebook pulls the repository on every run.
    # lr: run az1 trained at 1e-3 up to iteration ~190 (plateau), then 3e-4.
    "colab": dict(d_model=256, layers=8, heads=8, ff=1024, parallel_games=512, simulations=400, fast_simulations=64,
                  games_per_iteration=256, iterations=100_000, batch_size=1024, buffer_size=500_000,
                  min_buffer=50_000, eval_every=20, eval_games=20, eval_prev_games=40, eval_fixed_every=5,
                  save_buffer_every=5, lr=3e-4),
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
    # Opponents besides the reference mcts:1000, as tag=spec pairs (comma separated).
    eval_opponents="v1=mcts:3000:eval=v1:rounds=2",
    # Also play each snapshot against the previous one (1) and sum the Elo
    # differences (eval_{n}p_progress_elo); keeps measuring progress once the
    # fixed opponents lose every game.
    eval_previous=1,
    eval_prev_games=0,    # games per player count vs the previous snapshot (0: eval_games)
    # Play mcts:1000 and the eval_opponents only at every n-th evaluation (and
    # whenever there is no previous snapshot); once the network wins all those
    # games they cost time without measuring anything.
    eval_fixed_every=1,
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
    args.eval_opponents = dict(item.split("=", 1) for item in str(args.eval_opponents).split(",") if item)
    if args.eval_device == "auto":  # evaluate where we train (a GPU if training on one)
        args.eval_device = args.device
    if args.pipeline == "auto":
        args.pipeline = "on" if args.device.startswith("cuda") else "off"
    return args


def snapshot_iteration(path: str) -> int:
    return int(os.path.basename(path)[len("iter_"):-len(".pt")])


def previous_snapshot(run: str, iteration: int) -> str:
    """Newest evaluation snapshot (checkpoints/iter_XXXXX.pt) before `iteration`, or ""."""
    paths = [p for p in glob.glob(os.path.join(run, "checkpoints", "iter_*.pt")) if snapshot_iteration(p) < iteration]
    return max(paths, key=snapshot_iteration, default="")


def log(run: str, record: dict) -> None:
    with open(os.path.join(run, "log.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")


def evaluate(checkpoint: str, games: int, simulations: int, seed: int, player_counts: list[int],
             device: str = "cpu", opponents: dict[str, str] | None = None, previous: str = "",
             prev_games: int = 0, fixed: bool = True) -> dict:
    """Plays the network against each opponent: with n players, one network
    seat (rotating) and n - 1 opponent seats, `games` games per opponent and
    player count. A win rate of 1/n is the fair share.

    Against the reference mcts:1000 the Elo is on the fixed scale (reference =
    2000): eval_{n}p_elo with 95% interval. Against other opponents (tag ->
    bot spec, e.g. v1 -> MCTS + v1) the Elo *difference* to that opponent is
    reported: eval_{n}p_{tag}_elo_diff (> 0: the network is stronger).
    `previous` (a checkpoint) is added as opponent "prev" with the same search
    and `prev_games` games (0: `games`). fixed=False skips the reference and
    `opponents` (only sensible with `previous`).

    Each game starts with one random setup tree per player, and each such
    opening is played with the network in every seat (game counts are rounded
    up to a multiple of n). Without that, network vs previous snapshot would
    repeat the same n games: the game has no chance elements and the search
    plays deterministically."""
    import multiprocessing as mp
    from tools import tournament

    start = time.time()
    spec = f"az:{checkpoint}:sims={simulations}:device={device}"
    ref = tournament.REFERENCE_BOT
    opponents = {"ref": ref, **(opponents or {})} if fixed or not previous else {}
    if previous:
        opponents["prev"] = f"az:{previous}:sims={simulations}:device={device}"
    jobs = []
    for i, (tag, opp) in enumerate(opponents.items()):
        for n in player_counts:
            count = (prev_games or games) if tag == "prev" else games
            for g in range(math.ceil(count / n) * n):  # whole rounds: each opening in every seat
                seats = [opp] * n
                seats[g % n] = spec
                # One random setup tree per player, shared by the n games of a round.
                jobs.append((seats, seed * 1_000_003 + 100_000 * i + 1000 * n + g, 3,
                             n, seed * 1_000_003 + 1000 * n + g // n))
    with mp.get_context("forkserver").Pool(min(os.cpu_count() or 1, 12)) as pool:
        results = list(pool.imap_unordered(tournament.play_game, jobs))
    rng = random.Random(seed)
    record = {}
    for tag, opp in opponents.items():
        anchor = tournament.REFERENCE_RATING if tag == "ref" else 0.0
        fit = lambda gs, opp=opp, anchor=anchor: tournament.fit_elo([spec, opp], gs, opp, anchor)[spec]  # noqa: E731
        for n in player_counts:
            games_n = [g for g in results if len(g["seats"]) == n and opp in g["seats"]]
            boot = sorted(fit([games_n[rng.randrange(len(games_n))] for _ in games_n]) for _ in range(100))
            wins = sum(1.0 / len(g["winners"]) for g in games_n if any(g["seats"][i] == spec for i in g["winners"]))
            key = f"eval_{n}p_" if tag == "ref" else f"eval_{n}p_{tag}_"
            elo = "elo" if tag == "ref" else "elo_diff"
            record[key + "games"] = len(games_n)
            record[key + "win_rate"] = round(wins / len(games_n), 3)
            record[key + elo] = round(fit(games_n))
            record[key + elo + "_low"] = round(boot[2])    # 95% interval
            record[key + elo + "_high"] = round(boot[97])
            record[key + "points"] = round(sum(g["scores"][g["seats"].index(spec)] for g in games_n) / len(games_n), 1)
    record["eval_s"] = round(time.time() - start, 1)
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
    # Counters that survive restarts (stored in the checkpoint).
    totals = {"iteration": 0, "step": 0, "games": 0, "positions": 0, "evaluated": 0, "selfplay_s": 0.0,
              **{f"progress_elo_{n}p": 0.0 for n in (2, 3, 4)}}
    new_run = not os.path.exists(latest)
    meta = run_metadata(device)
    if os.path.exists(latest):
        model, data = load_checkpoint(latest, args.device)
        totals.update({k: data[k] for k in totals if k in data})
        print(f"resuming {args.run} at iteration {totals['iteration']}")
    else:
        model = PsNet(model_config).to(device)
        with open(os.path.join(args.run, "config.json"), "w") as f:
            json.dump({**vars(args), "model_config": asdict(model_config), "meta": meta}, f, indent=1)
    log(args.run, {"event": "start", "time": time.time(), "iteration": totals["iteration"],
                   "args": {k: v for k, v in vars(args).items()}, **meta})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if os.path.exists(latest) and "optimizer" in data:
        optimizer.load_state_dict(data["optimizer"])
    train_model = torch.compile(model) if args.compile else model
    evaluator = Evaluator(model, device)
    tensorboard = TensorBoard(os.path.join(args.run, "tensorboard"))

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
        model.train()
        sums = {"loss_policy": 0.0, "loss_value": 0.0, "loss_score": 0.0, "grad_norm": 0.0}
        finite_steps = 0  # fp16: steps with an overflow are skipped by the scaler
        lr = args.lr
        for _ in range(count):
            totals["step"] += 1
            lr = args.lr * min(1.0, totals["step"] / max(1, args.warmup_steps))
            for group in optimizer.param_groups:
                group["lr"] = lr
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
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            sums["loss_policy"] += lp.item()
            sums["loss_value"] += lv.item()
            sums["loss_score"] += ls.item()
            if math.isfinite(float(grad_norm)):
                sums["grad_norm"] += float(grad_norm)
                finite_steps += 1
        out = {k: round(v / max(1, count), 4) for k, v in sums.items()}
        out["grad_norm"] = round(sums["grad_norm"] / max(1, finite_steps), 4)
        if finite_steps < count:
            out["skipped_steps"] = count - finite_steps
        out["lr"] = lr
        return out

    def checkpoint(path: str, with_optimizer: bool = True) -> None:
        save_checkpoint(path, model, optimizer if with_optimizer else None, **totals)

    if new_run and args.init_data and args.pretrain_steps:
        t = time.time()
        pre = train_steps(args.pretrain_steps)
        checkpoint(latest)
        record = {"iteration": 0, "step": totals["step"], "time": time.time(), "pretrain_steps": args.pretrain_steps,
                  "train_s": round(time.time() - t, 1), **pre,
                  **prediction_metrics(model.eval(), buffer.sample(1024, device, recent=1024))}
        log(args.run, record)
        print("pretraining on teacher data:", " ".join(f"{k}={v}" for k, v in record.items() if k != "time"))

    n_pools = 2 if args.pipeline == "on" else 1
    pools = [ps_engine.SelfPlayPool(
        parallel_games=max(1, args.parallel_games // n_pools), player_counts=args.player_counts,
        revolutions=args.revolutions, temperature_moves=args.temperature_moves, temperature=args.temperature,
        leaves_per_game=args.leaves_per_game, simulations=args.simulations, c_puct=args.c_puct,
        fpu_reduction=args.fpu_reduction, dirichlet_alpha_total=args.dirichlet_alpha_total,
        dirichlet_eps=args.dirichlet_eps, seed=args.seed + 7919 * totals["iteration"] + 104729 * i,
        full_search_prob=args.full_search_prob, fast_simulations=args.fast_simulations,
    ) for i in range(n_pools)]
    buffers = [BatchBuffers(max(1, args.parallel_games // n_pools) * args.leaves_per_game) for _ in pools]
    print(f"model {count_parameters(model) / 1e6:.2f}M parameters on {device}; {args.parallel_games} parallel "
          f"games in {n_pools} pool(s); simulations {args.simulations} (full, {args.full_search_prob:.0%}) / "
          f"{args.fast_simulations} (fast)")

    while totals["iteration"] < args.iterations:
        totals["iteration"] += 1
        iteration = totals["iteration"]
        t0 = time.time()
        model.eval()
        evaluated_before = sum(pool.positions_evaluated for pool in pools)
        if n_pools == 2:
            samples = play_games_pipelined(pools, evaluator, args.games_per_iteration, buffers)
        else:
            samples = play_games(pools[0], evaluator, args.games_per_iteration, buffers[0])
        records = join_records([pool.take_game_records() for pool in pools])
        evaluated = sum(pool.positions_evaluated for pool in pools) - evaluated_before
        new = buffer.add(samples)
        t_play = time.time() - t0
        totals["games"] += len(records["players"])
        totals["positions"] += new
        totals["evaluated"] += evaluated
        totals["selfplay_s"] += t_play

        # Prediction quality on the newest positions, before training on them.
        validation = prediction_metrics(model, buffer.sample(1024, device, recent=min(new, 1024))) if new else {}

        losses, steps = {}, 0
        if buffer.size >= args.min_buffer:
            steps = max(1, math.ceil(new * args.sample_reuse / args.batch_size))
            losses = train_steps(steps)
        t_train = time.time() - t0 - t_play

        checkpoint(latest)
        record = {
            "iteration": iteration, "step": totals["step"], "time": time.time(),
            "games_total": totals["games"], "positions_total": totals["positions"],
            "games": len(records["players"]), "new_positions": new, "buffer": buffer.size, "train_steps": steps,
            "selfplay_s": round(t_play, 1), "train_s": round(t_train, 1),
            "games_per_s": round(len(records["players"]) / max(t_play, 1e-9), 2),
            "evals_per_s": round(evaluated / max(t_play, 1e-9)),
            "full_search_share": round(float(records["full_searches"].sum() / max(1, records["decisions"].sum())), 3),
            **losses, **validation, **game_stats(records),
        }
        if args.eval_every and args.eval_games and iteration % args.eval_every == 0:
            previous = previous_snapshot(args.run, iteration) if args.eval_previous else ""
            snapshot = os.path.join(args.run, "checkpoints", f"iter_{iteration:05d}.pt")
            checkpoint(snapshot, with_optimizer=False)
            fixed = not previous or (iteration // args.eval_every) % max(1, args.eval_fixed_every) == 0
            record.update(evaluate(snapshot, args.eval_games, args.eval_simulations, args.seed + iteration,
                                   args.eval_player_counts, args.eval_device, args.eval_opponents, previous,
                                   args.eval_prev_games, fixed))
            if args.eval_previous:
                if previous:
                    record["eval_prev_iteration"] = snapshot_iteration(previous)
                for n in args.eval_player_counts:
                    totals[f"progress_elo_{n}p"] += record.get(f"eval_{n}p_prev_elo_diff", 0)
                    record[f"eval_{n}p_progress_elo"] = round(totals[f"progress_elo_{n}p"])
                checkpoint(latest)  # keep the progress sums if the run stops now
        if args.save_buffer_every and iteration % args.save_buffer_every == 0:
            buffer.save(buffer_path)
        record["iteration_s"] = round(time.time() - t0, 1)
        log(args.run, record)
        tensorboard.write(record, totals["games"])
        print(" ".join(f"{k}={v}" for k, v in record.items() if k != "time"), flush=True)

    buffer.save(buffer_path)


if __name__ == "__main__":
    main()
