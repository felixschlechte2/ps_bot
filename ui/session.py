"""Game session for the UI: engine game, seats (human or bot), history, undo,
save and load. Holds no UI text; the frontend formats everything in German."""

from __future__ import annotations

import os
import random
import sys
from dataclasses import asdict, dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("PS_BUILD_DIR", os.path.join(ROOT, "build")))

import ps_engine  # noqa: E402

SEAT_TYPES = ("human", "random")


@dataclass
class Settings:
    num_players: int = 2
    revolutions: int = 3
    shadow_restriction: bool = False
    seats: list[str] = field(default_factory=lambda: ["human", "random"])

    def validate(self) -> None:
        if not 2 <= self.num_players <= 4:
            raise ValueError("num_players must be between 2 and 4")
        if self.revolutions not in (3, 4):
            raise ValueError("revolutions must be 3 or 4")
        if len(self.seats) != self.num_players or any(s not in SEAT_TYPES for s in self.seats):
            raise ValueError(f"seats must be {self.num_players} entries of {SEAT_TYPES}")


class RandomBot:
    """Picks a random legal action, ending the turn only with some probability
    so that games fill the board instead of passing all the time."""

    def __init__(self, rng: random.Random, end_turn_weight: float = 0.3):
        self.rng = rng
        self.end_turn_weight = end_turn_weight

    def choose(self, game: ps_engine.Game) -> int:
        actions = game.legal_actions()
        others = [a for a in actions if ps_engine.describe_action(a) != ("end",)]
        if others and self.rng.random() > self.end_turn_weight:
            return self.rng.choice(others)
        return self.rng.choice(actions)


def describe(action: int) -> dict:
    kind, *args = ps_engine.describe_action(action)
    return {"id": action, "kind": kind, "args": list(args)}


class Session:
    def __init__(self, settings: Settings | None = None, seed: int | None = None):
        self.rng = random.Random(seed)
        self.bots = {"random": RandomBot(self.rng)}
        self.new_game(settings or Settings())

    # --- Game control ------------------------------------------------------

    def new_game(self, settings: Settings) -> None:
        settings.validate()
        self.settings = settings
        self.game = self._fresh_game()
        self.history: list[tuple[int, int]] = []  # (player, action)

    def apply(self, action: int) -> None:
        player = self.game.current_player
        self.game.apply(action)  # raises ValueError on illegal actions
        self.history.append((player, action))

    def current_seat(self) -> str | None:
        if self.game.phase == "game_over":
            return None
        return self.settings.seats[self.game.current_player]

    def bot_step(self) -> int:
        seat = self.current_seat()
        if seat is None or seat == "human":
            raise ValueError("it is not a bot's turn")
        action = self.bots[seat].choose(self.game)
        self.apply(action)
        return action

    def undo(self, to_human: bool = True) -> None:
        """Takes back the last action; with to_human, also every bot action
        after the last human action, so a human gets their decision back."""
        if not self.history:
            return
        if to_human and any(self.settings.seats[p] == "human" for p, _ in self.history):
            while self.history and self.settings.seats[self.history[-1][0]] != "human":
                self.history.pop()
        if self.history:
            self.history.pop()
        self._replay()

    # --- Save / load -------------------------------------------------------

    def save(self) -> dict:
        return {"settings": asdict(self.settings), "actions": [a for _, a in self.history]}

    def load(self, data: dict) -> None:
        settings = Settings(**data["settings"])
        settings.validate()
        self.settings = settings
        self.history = []
        self.game = self._fresh_game()
        for action in data["actions"]:
            self.apply(int(action))

    # --- State for the frontend --------------------------------------------

    def state(self) -> dict:
        g = self.game
        rules = g.rules()
        shadow = g.shadow_heights()
        locked = set(g.locked())
        cells = []
        for c, piece in enumerate(g.cells()):
            q, r = ps_engine.cell_coord(c)
            cells.append({
                "id": c,
                "q": q,
                "r": r,
                "leaves": 4 - max(abs(q), abs(r), abs(q + r)),
                "piece": None if piece is None else {"owner": piece[0], "size": piece[1]},
                "shadow": shadow[c],
                "locked": c in locked,
            })

        over = g.phase == "game_over"
        scores = g.final_scores()
        players = []
        for p in range(g.num_players):
            info = g.player(p)
            info["seat"] = self.settings.seats[p]
            info["final_score"] = scores[p]
            info["buy_prices"] = [g.buy_price(p, k) for k in range(4)]
            players.append(info)

        piles = [
            {"leaves": i + 1, "remaining": values[taken:]}
            for i, (values, taken) in enumerate(zip(rules["piles"], g.pile_taken))
        ]

        return {
            "settings": asdict(self.settings),
            "rules": rules,
            "phase": g.phase,
            "round": g.round,
            "sun": g.sun,
            "current_player": g.current_player,
            "first_player": g.first_player,
            "current_seat": self.current_seat(),
            "cells": cells,
            "players": players,
            "piles": piles,
            "legal": [describe(a) for a in g.legal_actions()],
            "log": [{"player": p, **describe(a)} for p, a in self.history],
            "winners": g.winners() if over else [],
            "can_undo": bool(self.history),
        }

    # --- Internals -----------------------------------------------------------

    def _fresh_game(self) -> ps_engine.Game:
        s = self.settings
        return ps_engine.Game(s.num_players, s.revolutions, s.shadow_restriction)

    def _replay(self) -> None:
        moves = self.history
        self.history = []
        self.game = self._fresh_game()
        for _, action in moves:
            self.apply(action)
