"""Runs the C++ self-play pool with the network as evaluator."""

from __future__ import annotations

import numpy as np

import alphazero  # noqa: F401
import ps_engine


class BatchBuffers:
    """Reusable input arrays for evaluating up to `rows` positions."""

    def __init__(self, rows: int):
        self.rows = rows
        self.cells = np.zeros((rows, ps_engine.NUM_CELLS, ps_engine.CELL_FEATURES), np.float32)
        self.players = np.zeros((rows, ps_engine.MAX_PLAYERS, ps_engine.PLAYER_FEATURES), np.float32)
        self.glob = np.zeros((rows, ps_engine.GLOBAL_FEATURES), np.float32)
        self.mask = np.zeros((rows, ps_engine.MAX_PLAYERS), np.float32)

    def views(self, n: int):
        if n > self.rows:
            self.__init__(max(n, 2 * self.rows))
        return self.cells[:n], self.players[:n], self.glob[:n], self.mask[:n]


def play_games(pool: ps_engine.SelfPlayPool, evaluator, games: int, buffers: BatchBuffers | None = None) -> dict:
    """Continues self-play until `games` more games are finished; returns the
    training samples of all games finished in that time."""
    buffers = buffers or BatchBuffers(1024)
    target = pool.games_finished + games
    while pool.games_finished < target:
        n = pool.prepare()
        if n == 0:
            continue
        cells, players, glob, mask = buffers.views(n)
        pool.encode_pending(cells, players, glob, mask)
        logits, wins = evaluator(cells, players, glob, mask)
        pool.deliver(logits, wins)
    return pool.take_samples()
