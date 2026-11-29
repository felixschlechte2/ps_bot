"""Statistics for the training log: self-play games, prediction quality on the
newest positions, and run metadata."""

from __future__ import annotations

import platform
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

import alphazero


def game_stats(records: dict) -> dict:
    """Per player count: games, decisions, scores, margin, first-player wins.
    `records` is the output of SelfPlayPool.take_game_records()."""
    out = {}
    players = records["players"]
    for n in sorted(set(players.tolist())):
        sel = players == n
        scores = records["scores"][sel][:, :n].astype(np.float64)
        winners = records["winners"][sel]
        win_bits = (winners[:, None] >> np.arange(n)) & 1
        shares = win_bits / win_bits.sum(1, keepdims=True)
        top = np.sort(scores, axis=1)
        p = f"selfplay_{n}p_"
        out[p + "games"] = int(sel.sum())
        out[p + "decisions"] = round(float(records["decisions"][sel].mean()), 1)
        out[p + "winner_score"] = round(float(top[:, -1].mean()), 1)
        out[p + "loser_score"] = round(float(top[:, :-1].mean()), 1)
        out[p + "margin"] = round(float((top[:, -1] - top[:, -2]).mean()), 1)
        out[p + "start_player_wins"] = round(float(shares[:, 0].mean()), 3)  # fair share 1/n
        out[p + "shared_wins"] = round(float((win_bits.sum(1) > 1).mean()), 3)
    return out


def join_records(parts: list[dict]) -> dict:
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


@torch.inference_mode()
def prediction_metrics(model, batch: dict) -> dict:
    """How well the network predicts search and game outcomes on `batch`
    (usually the newest positions, not trained on yet)."""
    policy, win_logits, score = model(batch["cells"], batch["players"], batch["glob"], batch["mask"])
    policy, win_logits, score = policy.float(), win_logits.float(), score.float()
    target = batch["policy"]
    log_p = F.log_softmax(policy, dim=1)
    entropy = -(target * torch.log(target.clamp_min(1e-12))).sum(1)
    cross = -(target * log_p).sum(1)
    top1 = (policy.argmax(1) == target.argmax(1)).float()

    mask = batch["mask"]
    result = batch["result"]
    probs = torch.softmax(win_logits, dim=1).nan_to_num(0.0)
    decisive = (result.max(1).values > 0.99)  # positions of games with a single winner
    correct = (probs.argmax(1) == result.argmax(1)).float()
    brier = (((probs - result) ** 2) * mask).sum(1)
    score_error = ((score - batch["score"]).abs() * mask).sum(1) / mask.sum(1) * 100
    return {
        "val_policy_top1": round(top1.mean().item(), 3),
        "val_policy_kl": round((cross - entropy).mean().item(), 4),
        "val_target_entropy": round(entropy.mean().item(), 3),
        "val_value_accuracy": round(correct[decisive].mean().item(), 3) if decisive.any() else None,
        "val_value_brier": round(brier.mean().item(), 4),
        "val_score_error": round(score_error.mean().item(), 2),
    }


def run_metadata(device: torch.device) -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", alphazero.ROOT, *args], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    meta = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "host": platform.node(),
        "device": str(device),
    }
    if device.type == "cuda":
        meta["gpu"] = torch.cuda.get_device_name(device)
    return meta


class TensorBoard:
    """Writes numeric log values to TensorBoard if it is installed (optional)."""

    def __init__(self, log_dir: str):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            self.writer = None
            print("tensorboard not installed: logging to log.jsonl only (pip install tensorboard)")
            return
        self.writer = SummaryWriter(log_dir)

    def write(self, record: dict, step: int) -> None:
        if self.writer is None:
            return
        for key, value in record.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and key not in ("iteration", "time"):
                group = key.split("_")[0]
                self.writer.add_scalar(f"{group}/{key}", value, step)
        self.writer.flush()
