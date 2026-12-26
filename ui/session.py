"""Game session for the UI: engine game, seats (human or bot), history, undo,
save and load. Holds no UI text; the frontend formats everything in German."""

from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("PS_BUILD_DIR", os.path.join(ROOT, "build")))

import ps_engine  # noqa: E402

SEAT_TYPES = ("human", "random", "mcts", "az")
MAX_NAME = 20


@dataclass
class Settings:
    num_players: int = 2
    revolutions: int = 3
    shadow_restriction: bool = False
    seats: list[str] = field(default_factory=lambda: ["human", "mcts"])
    mcts_iterations: int = 5000
    az_checkpoint: str = "latest"  # .pt file, run directory or newest under runs/
    az_simulations: int = 200
    names: list[str] = field(default_factory=list)  # optional, one per seat; "" = colour name

    def validate(self) -> None:
        if not 2 <= self.num_players <= 4:
            raise ValueError("num_players must be between 2 and 4")
        if self.revolutions not in (3, 4):
            raise ValueError("revolutions must be 3 or 4")
        if len(self.seats) != self.num_players or any(s not in SEAT_TYPES for s in self.seats):
            raise ValueError(f"seats must be {self.num_players} entries of {SEAT_TYPES}")
        if self.names:
            if len(self.names) != self.num_players or not all(isinstance(n, str) for n in self.names):
                raise ValueError(f"names must be {self.num_players} strings (or left out)")
            self.names = [n.strip() for n in self.names]
            if any(len(n) > MAX_NAME for n in self.names):
                raise ValueError(f"names can have at most {MAX_NAME} characters")
        if not 10 <= self.mcts_iterations <= 200_000:
            raise ValueError("mcts_iterations must be between 10 and 200000")
        if "az" in self.seats:
            if not 1 <= self.az_simulations <= 100_000:
                raise ValueError("az_simulations must be between 1 and 100000")
            from alphazero.bot import resolve_checkpoint

            resolve_checkpoint(self.az_checkpoint)  # raises ValueError if missing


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


class MctsBot:
    """C++ MCTS; keeps its search tree between the actions of a turn."""

    def __init__(self, iterations: int, seed: int):
        self.mcts = ps_engine.Mcts(iterations=iterations, seed=seed)

    def choose(self, game: ps_engine.Game) -> int:
        return self.mcts.search(game)

    def info(self, game: ps_engine.Game) -> dict:
        """Stats of the last search; call before applying the chosen action."""
        stats = self.mcts.stats()
        cells = game.cells()

        def size_on(action: dict) -> int:
            piece = cells[action["args"][0]] if action["args"] and action["kind"] != "buy" else None
            return piece[1] if piece else 0

        return {
            "iterations": stats["iterations"],
            "elapsed_ms": round(stats["elapsed_ms"], 1),
            "reused_visits": stats["reused_visits"],
            "win_chances": [round(x, 3) for x in stats["win_chances"]],
            "top": [
                {**d, "size": size_on(d), "visits": c["visits"], "value": round(c["value"], 3)}
                for c in stats["children"][:5]
                for d in [describe(c["action"])]
            ],
        }


class AzSeatBot:
    """AlphaZero network with PUCT search (needs a trained checkpoint)."""

    def __init__(self, checkpoint: str, simulations: int, seed: int):
        from alphazero.bot import AzBot

        self.bot = AzBot(checkpoint, seed=seed, simulations=simulations, leaves=8, threads=0)

    def choose(self, game: ps_engine.Game) -> int:
        start = time.perf_counter()
        action = self.bot.choose(game)
        self.elapsed_ms = (time.perf_counter() - start) * 1000
        return action

    def info(self, game: ps_engine.Game) -> dict:
        """Search results in the same format as MctsBot.info."""
        search = self.bot.search
        cells = game.cells()
        children = search.root_children() if search.has_choice() else []

        def size_on(action: dict) -> int:
            piece = cells[action["args"][0]] if action["args"] and action["kind"] != "buy" else None
            return piece[1] if piece else 0

        return {
            "iterations": search.root_visits() if children else 0,
            "elapsed_ms": round(getattr(self, "elapsed_ms", 0.0), 1),
            "reused_visits": 0,
            "win_chances": [round(x, 3) for x in search.win_chances()] if children else [],
            "top": [
                {**d, "size": size_on(d), "visits": c["visits"], "value": round(c["value"], 3)}
                for c in children[:5]
                for d in [describe(c["action"])]
            ] or [{**describe(game.legal_actions()[0]), "size": 0, "visits": 0, "value": 0.0}],
        }


def describe(action: int) -> dict:
    kind, *args = ps_engine.describe_action(action)
    return {"id": action, "kind": kind, "args": list(args)}


class Session:
    def __init__(self, settings: Settings | None = None, seed: int | None = None):
        self.rng = random.Random(seed)
        self.new_game(settings or Settings())

    # --- Game control ------------------------------------------------------

    def new_game(self, settings: Settings) -> None:
        settings.validate()
        self.settings = settings
        self.game = self._fresh_game()
        self.history: list[tuple[int, int]] = []  # (player, action)
        self._make_bots()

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
        player = self.game.current_player
        bot = self.bots[player]
        action = bot.choose(self.game)
        if hasattr(bot, "info"):
            # Collect all decisions of the bot's current turn.
            continues_turn = (
                self.history
                and self.history[-1][0] == player
                and ps_engine.describe_action(self.history[-1][1]) != ("end",)
                and self.last_bot_turn
                and self.last_bot_turn["player"] == player
            )
            if not continues_turn:
                self.last_bot_turn = {"player": player, "decisions": []}
            info = bot.info(self.game)
            self.last_bot_turn["decisions"].append({"chosen": describe(action), **info})
            self._set_win_chances(info, "bot", player)
        self.apply(action)
        return action

    def analyse(self) -> None:
        """Lets MCTS assess the current position without making a move."""
        if self.game.phase == "game_over":
            raise ValueError("the game is over")
        bot = MctsBot(self.settings.mcts_iterations, self.rng.randrange(1, 2**31))
        bot.choose(self.game)
        self._set_win_chances(bot.info(self.game), "analysis", self.game.current_player)

    def _set_win_chances(self, info: dict, source: str, player: int) -> None:
        if not info["win_chances"]:
            return  # only one legal action: nothing was simulated
        self.win_chances = {
            "values": info["win_chances"],
            "source": source,
            "player": player,
            "round": self.game.round,
            "move": len(self.history),  # number of actions before the search
            "iterations": info["iterations"] + info["reused_visits"],
            "top": info["top"][:3] if source == "analysis" else [],
        }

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
        self.last_bot_turn = None
        self.win_chances = None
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
        self._make_bots()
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
            "last_bot_turn": self.last_bot_turn,
            "win_chances": self.win_chances,
        }

    # --- Internals -----------------------------------------------------------

    def _make_bots(self) -> None:
        """One bot per seat (None for humans); each MCTS seat has its own tree."""
        self.last_bot_turn = None
        self.win_chances = None
        self.bots = []
        for seat in self.settings.seats:
            if seat == "random":
                self.bots.append(RandomBot(self.rng))
            elif seat == "mcts":
                self.bots.append(MctsBot(self.settings.mcts_iterations, self.rng.randrange(1, 2**31)))
            elif seat == "az":
                self.bots.append(AzSeatBot(self.settings.az_checkpoint, self.settings.az_simulations,
                                           self.rng.randrange(1, 2**31)))
            else:
                self.bots.append(None)

    def _fresh_game(self) -> ps_engine.Game:
        s = self.settings
        return ps_engine.Game(s.num_players, s.revolutions, s.shadow_restriction)

    def _replay(self) -> None:
        moves = self.history
        self.history = []
        self.game = self._fresh_game()
        for _, action in moves:
            self.apply(action)
