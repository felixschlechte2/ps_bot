"""Slow, straightforward reference implementation of the rules in docs/RULES.md.

Written for readability, not speed. It is used only to cross-check the C++
engine. Cell indices and sun directions match engine/include/ps/board.hpp.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

SEED, SMALL, MEDIUM, LARGE = 0, 1, 2, 3
RADIUS = 3
DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]


def hex_length(q: int, r: int) -> int:
    return max(abs(q), abs(r), abs(q + r))


CELLS = [
    (q, r)
    for r in range(-RADIUS, RADIUS + 1)
    for q in range(-RADIUS, RADIUS + 1)
    if hex_length(q, r) <= RADIUS
]
INDEX = {qr: i for i, qr in enumerate(CELLS)}


def distance(a: int, b: int) -> int:
    (qa, ra), (qb, rb) = CELLS[a], CELLS[b]
    return hex_length(qa - qb, ra - rb)


def ring(cell: int) -> int:
    return hex_length(*CELLS[cell])


def leaves(cell: int) -> int:
    return 4 - ring(cell)


@dataclass
class Config:
    num_players: int = 2
    revolutions: int = 3
    shadow_restriction: bool = False
    light_cap: int = 20
    plant_cost: int = 1
    harvest_cost: int = 4
    grow_cost: tuple = (1, 2, 3)  # to small, medium, large
    capacity: tuple = (4, 4, 3, 2)
    prices: tuple = ((1, 1, 2, 2), (2, 2, 3, 3), (3, 3, 4), (4, 5))
    initial_available: tuple = (2, 4, 1, 0)
    setup_trees: int = 2
    piles: tuple = (
        (14, 14, 13, 13, 13, 12, 12, 12, 12),
        (17, 16, 16, 14, 14, 13, 13),
        (19, 18, 18, 17, 17),
        (22, 21, 20),
    )
    light_row_length: int = 3  # light track rows {0,1,2}, {3,4,5}, ...
    empty_pile_bonus: int = 1  # harvest with all matching/lower piles empty

    @staticmethod
    def default(num_players: int) -> "Config":
        cfg = Config(num_players=num_players)
        if num_players == 2:
            cfg.piles = cfg.piles[:3] + ((),)
        return cfg

    @property
    def num_rounds(self) -> int:
        return self.revolutions * 6


@dataclass
class Player:
    light: int = 0
    on_player_board: list = field(default_factory=list)
    available: list = field(default_factory=list)
    score: int = 0


@dataclass
class State:
    cfg: Config
    board: dict = field(default_factory=dict)  # cell -> (owner, size)
    players: list = field(default_factory=list)
    piles: list = field(default_factory=list)  # remaining tokens, top first
    locked: set = field(default_factory=set)
    phase: str = "setup"  # "setup", "life_cycle", "game_over"
    round: int = 0
    sun: int = 0
    first_player: int = 0
    current: int = 0
    turns_done: int = 0

    def clone(self) -> "State":
        return copy.deepcopy(self)


def new_game(cfg: Config) -> State:
    s = State(cfg=cfg)
    s.players = [
        Player(on_player_board=list(cfg.capacity), available=list(cfg.initial_available))
        for _ in range(cfg.num_players)
    ]
    s.piles = [list(p) for p in cfg.piles]
    return s


# --- Sun -------------------------------------------------------------------


def shadow_heights(s: State) -> list[int]:
    dq, dr = DIRS[s.sun]
    heights = [0] * len(CELLS)
    for cell, (_, size) in s.board.items():
        q, r = CELLS[cell]
        for k in range(1, size + 1):
            target = INDEX.get((q + k * dq, r + k * dr))
            if target is None:
                break
            heights[target] = max(heights[target], size)
    return heights


def is_shadowed(heights: list[int], cell: int, size: int) -> bool:
    return heights[cell] >= max(size, 1)


def photosynthesis(s: State) -> None:
    heights = shadow_heights(s)
    for cell, (owner, size) in s.board.items():
        if size > 0 and size > heights[cell]:
            p = s.players[owner]
            p.light = min(s.cfg.light_cap, p.light + size)


# --- Actions -----------------------------------------------------------------
# ("setup", cell) | ("buy", size) | ("plant", src, dst) | ("grow", cell)
# | ("harvest", cell) | ("end",)


def buy_price(s: State, player: int, size: int) -> int:
    n = s.players[player].on_player_board[size]
    return s.cfg.prices[size][s.cfg.capacity[size] - n]


def legal_actions(s: State) -> list[tuple]:
    if s.phase == "game_over":
        return []
    if s.phase == "setup":
        return [
            ("setup", c) for c in range(len(CELLS)) if ring(c) == RADIUS and c not in s.board
        ]

    me = s.current
    p = s.players[me]
    cfg = s.cfg
    heights = shadow_heights(s)
    actions: list[tuple] = []

    for size in range(4):
        if p.on_player_board[size] > 0 and buy_price(s, me, size) <= p.light:
            actions.append(("buy", size))

    for src, (owner, size) in sorted(s.board.items()):
        if owner != me or src in s.locked:
            continue
        # Plant
        if size >= 1 and p.available[SEED] > 0 and p.light >= cfg.plant_cost:
            for dst in range(len(CELLS)):
                if dst in s.board or dst in s.locked:
                    continue
                if not 1 <= distance(src, dst) <= size:
                    continue
                if cfg.shadow_restriction and is_shadowed(heights, dst, SEED):
                    continue
                actions.append(("plant", src, dst))
        # Grow
        if size < LARGE and p.available[size + 1] > 0 and p.light >= cfg.grow_cost[size]:
            if not (cfg.shadow_restriction and is_shadowed(heights, src, size)):
                actions.append(("grow", src))
        # Harvest
        if size == LARGE and p.light >= cfg.harvest_cost:
            actions.append(("harvest", src))

    actions.append(("end",))
    return actions


def _return_piece(p: Player, cfg: Config, size: int) -> None:
    if p.on_player_board[size] < cfg.capacity[size]:
        p.on_player_board[size] += 1  # otherwise it goes to the box


def _take_token(s: State, cell: int) -> int:
    pile = leaves(cell) - 1
    while pile >= 0 and not s.piles[pile]:
        pile -= 1
    return s.piles[pile].pop(0) if pile >= 0 else s.cfg.empty_pile_bonus


def apply_action(s: State, action: tuple) -> None:
    assert action in legal_actions(s), action
    kind = action[0]
    me = s.current
    p = s.players[me]
    cfg = s.cfg

    if kind == "setup":
        s.board[action[1]] = (me, SMALL)
        p.available[SMALL] -= 1
        s.turns_done += 1
        s.current = (s.current + 1) % cfg.num_players
        if s.turns_done == cfg.setup_trees * cfg.num_players:
            s.phase = "life_cycle"
            s.turns_done = 0
            s.current = s.first_player
            photosynthesis(s)  # first round: the sun does not move
    elif kind == "buy":
        size = action[1]
        p.light -= buy_price(s, me, size)
        p.on_player_board[size] -= 1
        p.available[size] += 1
    elif kind == "plant":
        _, src, dst = action
        p.light -= cfg.plant_cost
        p.available[SEED] -= 1
        s.board[dst] = (me, SEED)
        s.locked.update((src, dst))
    elif kind == "grow":
        cell = action[1]
        size = s.board[cell][1]
        p.light -= cfg.grow_cost[size]
        p.available[size + 1] -= 1
        _return_piece(p, cfg, size)
        s.board[cell] = (me, size + 1)
        s.locked.add(cell)
    elif kind == "harvest":
        cell = action[1]
        p.light -= cfg.harvest_cost
        del s.board[cell]
        _return_piece(p, cfg, LARGE)
        p.score += _take_token(s, cell)
        s.locked.add(cell)
    elif kind == "end":
        s.locked.clear()
        s.turns_done += 1
        s.current = (s.current + 1) % cfg.num_players
        if s.turns_done == cfg.num_players:
            s.turns_done = 0
            s.first_player = (s.first_player + 1) % cfg.num_players
            s.current = s.first_player
            s.round += 1
            if s.round == cfg.num_rounds:
                s.phase = "game_over"
            else:
                s.sun = (s.sun + 1) % 6
                photosynthesis(s)


# --- Result ------------------------------------------------------------------


def final_scores(s: State) -> list[int]:
    def light_points(light: int) -> int:
        """1 point per started row of the light track; 0 light scores nothing."""
        return 0 if light == 0 else light // s.cfg.light_row_length + 1

    return [p.score + light_points(p.light) for p in s.players]


def winners(s: State) -> list[int]:
    """Players sharing the win after the tie-break on pieces on the board."""
    scores = final_scores(s)
    pieces = [sum(1 for owner, _ in s.board.values() if owner == i) for i in range(len(scores))]
    best = max(zip(scores, pieces))
    return [i for i in range(len(scores)) if (scores[i], pieces[i]) == best]
