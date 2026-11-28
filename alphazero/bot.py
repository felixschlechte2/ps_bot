"""AlphaZero bot: PUCT search with a trained network (for tournaments and the UI)."""

from __future__ import annotations

import glob
import os

import torch

import alphazero  # noqa: F401
import ps_engine
from alphazero.model import Evaluator, load_checkpoint
from alphazero.selfplay import BatchBuffers

_MODEL_CACHE: dict[tuple[str, float], Evaluator] = {}


def resolve_checkpoint(path: str) -> str:
    """Accepts a checkpoint file, a run directory (uses its latest checkpoint)
    or 'latest' (newest checkpoint under runs/)."""
    if path == "latest":
        candidates = glob.glob(os.path.join(alphazero.ROOT, "runs", "*", "checkpoints", "latest.pt"))
        if not candidates:
            raise ValueError("no checkpoint found under runs/*/checkpoints/latest.pt")
        return max(candidates, key=os.path.getmtime)
    if os.path.isdir(path):
        path = os.path.join(path, "checkpoints", "latest.pt")
    if not os.path.isfile(path):
        raise ValueError(f"checkpoint not found: {path}")
    return path


def load_evaluator(path: str, device: str = "cpu") -> Evaluator:
    path = resolve_checkpoint(path)
    key = (path, os.path.getmtime(path))
    if key not in _MODEL_CACHE:
        model, _ = load_checkpoint(path, device)
        _MODEL_CACHE[key] = Evaluator(model, device)
    return _MODEL_CACHE[key]


class AzBot:
    def __init__(self, checkpoint: str, seed: int = 1, simulations: int = 200, leaves: int = 8,
                 c_puct: float = 1.25, fpu_reduction: float = 0.1, threads: int = 1, device: str = "cpu"):
        if threads > 0:
            torch.set_num_threads(threads)
        self.evaluator = load_evaluator(checkpoint, device)
        self.simulations = simulations
        self.leaves = leaves
        self.search = ps_engine.AzSearch(simulations=simulations, c_puct=c_puct,
                                         fpu_reduction=fpu_reduction, seed=seed)
        self.buffers = BatchBuffers(leaves)

    def choose(self, game: ps_engine.Game) -> int:
        self.search.set_root(game)
        if not self.search.has_choice():
            return game.legal_actions()[0]
        while self.search.root_visits() < self.simulations:
            n = self.search.collect(self.leaves, self.simulations)
            if n == 0:
                continue
            cells, players, glob_, mask = self.buffers.views(n)
            self.search.encode_pending(cells, players, glob_, mask)
            logits, wins = self.evaluator(cells, players, glob_, mask)
            self.search.deliver(logits, wins)
        return self.search.choose(0.0)
