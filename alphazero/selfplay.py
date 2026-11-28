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


def play_games_pipelined(pools: list, evaluator, games: int, buffers: list[BatchBuffers]) -> dict:
    """Like play_games with two pools: while the GPU evaluates one pool's batch,
    the CPU prepares the other one. Needs an evaluator with submit()/result()."""
    a, b = pools
    ba, bb = buffers

    def prepare_and_submit(pool, buf):
        n = pool.prepare()
        cells, players, glob, mask = buf.views(n)
        pool.encode_pending(cells, players, glob, mask)
        return evaluator.submit(cells, players, glob, mask) if n else None

    def deliver(pool, handle):
        if handle is not None:
            pool.deliver(*evaluator.result(handle))

    target = a.games_finished + b.games_finished + games
    handle_a = prepare_and_submit(a, ba)
    while a.games_finished + b.games_finished < target:
        handle_b = prepare_and_submit(b, bb)  # CPU work while the GPU runs batch a
        deliver(a, handle_a)
        handle_a = prepare_and_submit(a, ba)  # CPU work while the GPU runs batch b
        deliver(b, handle_b)
    deliver(a, handle_a)  # never leave leaves waiting in a pool
    sa, sb = a.take_samples(), b.take_samples()
    return {key: _join(key, sa[key], sb[key]) for key in sa}


def _join(key, x, y):
    if key == "policy_offsets":  # offsets of the second part continue after the first
        return np.concatenate([x, y[1:] + x[-1]])
    return np.concatenate([x, y])
