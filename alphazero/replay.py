"""Replay buffer of training positions (ring buffer of raw engine states)."""

from __future__ import annotations

import numpy as np
import torch

import alphazero  # noqa: F401
import ps_engine

POLICY_ENTRIES = 96  # visited actions kept per position (most visited first)


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = capacity
        self.size = 0
        self.next = 0
        self.total_added = 0
        self.rng = np.random.default_rng(seed)
        self.states = np.zeros((capacity, ps_engine.STATE_BYTES), np.uint8)
        self.revolutions = np.zeros(capacity, np.uint8)
        self.restriction = np.zeros(capacity, np.uint8)
        self.win = np.zeros((capacity, ps_engine.MAX_PLAYERS), np.float32)
        self.score = np.zeros((capacity, ps_engine.MAX_PLAYERS), np.float32)
        self.search_value = np.zeros((capacity, ps_engine.MAX_PLAYERS), np.float32)
        self.policy_actions = np.full((capacity, POLICY_ENTRIES), -1, np.int16)
        self.policy_probs = np.zeros((capacity, POLICY_ENTRIES), np.float16)

    def add(self, samples: dict) -> int:
        """Adds the output of SelfPlayPool.take_samples(); returns the count."""
        n = len(samples["revolutions"])
        offsets = samples["policy_offsets"]
        for i in range(n):
            j = self.next
            self.states[j] = samples["states"][i]
            self.revolutions[j] = samples["revolutions"][i]
            self.restriction[j] = samples["shadow_restriction"][i]
            self.win[j] = samples["win_share"][i]
            self.score[j] = samples["score"][i]
            self.search_value[j] = samples.get("search_value", samples["win_share"])[i]
            acts = samples["policy_actions"][offsets[i]:offsets[i + 1]]
            probs = samples["policy_probs"][offsets[i]:offsets[i + 1]]
            if len(acts) > POLICY_ENTRIES:
                keep = np.argsort(-probs)[:POLICY_ENTRIES]
                acts, probs = acts[keep], probs[keep]
            probs = probs / probs.sum()
            self.policy_actions[j] = -1
            self.policy_probs[j] = 0
            self.policy_actions[j, :len(acts)] = acts
            self.policy_probs[j, :len(acts)] = probs
            self.next = (j + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
        self.total_added += n
        return n

    def sample(self, batch_size: int, device, q_weight: float = 0.0, recent: int = 0) -> dict:
        """Random batch. Value target = (1 - q_weight) * game result
        + q_weight * search win chances (less noisy than the result alone);
        "result" holds the plain game result. With `recent`, the newest
        positions are used instead (each once, for validation)."""
        if recent:
            batch_size = min(recent, self.size, batch_size)
            idx = (self.next - 1 - np.arange(batch_size)) % self.capacity
        else:
            idx = self.rng.integers(0, self.size, batch_size)
        cells = np.zeros((batch_size, ps_engine.NUM_CELLS, ps_engine.CELL_FEATURES), np.float32)
        players = np.zeros((batch_size, ps_engine.MAX_PLAYERS, ps_engine.PLAYER_FEATURES), np.float32)
        glob = np.zeros((batch_size, ps_engine.GLOBAL_FEATURES), np.float32)
        mask = np.zeros((batch_size, ps_engine.MAX_PLAYERS), np.float32)
        ps_engine.encode_states(np.ascontiguousarray(self.states[idx]), self.revolutions[idx],
                                self.restriction[idx], cells, players, glob, mask)
        policy = np.zeros((batch_size, ps_engine.NUM_ACTIONS), np.float32)
        acts = self.policy_actions[idx]
        rows, cols = np.nonzero(acts >= 0)
        policy[rows, acts[rows, cols]] = self.policy_probs[idx][rows, cols]
        t = lambda a: torch.from_numpy(a).to(device, non_blocking=True)  # noqa: E731
        return {
            "cells": t(cells), "players": t(players), "glob": t(glob), "mask": t(mask),
            "policy": t(policy),
            "win": t(((1 - q_weight) * self.win[idx] + q_weight * self.search_value[idx]).astype(np.float32)),
            "result": t(self.win[idx]),
            "score": t(self.score[idx] / 100.0),
        }

    def save(self, path: str) -> None:
        n = self.size
        np.savez_compressed(
            path, states=self.states[:n], revolutions=self.revolutions[:n], restriction=self.restriction[:n],
            win=self.win[:n], score=self.score[:n], search_value=self.search_value[:n], policy_actions=self.policy_actions[:n],
            policy_probs=self.policy_probs[:n], meta=np.array([self.next, self.total_added]),
        )

    def load(self, path: str) -> None:
        """Loads a saved buffer. If it holds more positions than the capacity,
        the newest ones are kept (e.g. when the buffer size is reduced)."""
        data = np.load(path)
        saved = len(data["revolutions"])
        next_saved, self.total_added = (int(x) for x in data["meta"])
        # Saved order is the ring order; the oldest position sits at `next`.
        order = (next_saved + np.arange(saved)) % max(1, saved)
        keep = order[saved - min(saved, self.capacity):]
        n = len(keep)
        values = data["search_value"] if "search_value" in data else data["win"]
        self.search_value[:n] = values[keep]
        for name, arr in [("states", self.states), ("revolutions", self.revolutions),
                          ("restriction", self.restriction), ("win", self.win), ("score", self.score),
                          ("policy_actions", self.policy_actions), ("policy_probs", self.policy_probs)]:
            arr[:n] = data[name][keep]
        self.size = n
        self.next = n % self.capacity
