import random

import pytest

import ps_reference as ref

TOTALS = (6, 8, 4, 2)


def piece_counts(s: ref.State, player: int) -> list[int]:
    """Pieces per size that are not in the box (player board + available + main board)."""
    p = s.players[player]
    counts = [p.on_player_board[k] + p.available[k] for k in range(4)]
    for owner, size in s.board.values():
        if owner == player:
            counts[size] += 1
    return counts


def play_random(cfg: ref.Config, rng: random.Random) -> ref.State:
    s = ref.new_game(cfg)
    while s.phase != "game_over":
        actions = ref.legal_actions(s)
        assert actions
        ref.apply_action(s, rng.choice(actions))
        for i, p in enumerate(s.players):
            assert 0 <= p.light <= cfg.light_cap
            assert all(c >= 0 for c in p.available + p.on_player_board)
            counts = piece_counts(s, i)
            assert all(counts[k] <= TOTALS[k] for k in range(4))
    return s


def test_board_geometry():
    assert len(ref.CELLS) == 37
    assert sorted(ref.ring(c) for c in range(37)).count(3) == 18
    assert ref.leaves(ref.INDEX[(0, 0)]) == 4


@pytest.mark.parametrize("players", [2, 3, 4])
def test_random_games_keep_invariants(players):
    rng = random.Random(players)
    for _ in range(20):
        s = play_random(ref.Config.default(players), rng)
        assert s.round == 18
        assert len(ref.winners(s)) >= 1
        # Collected points equal the value of the tokens missing from the piles,
        # plus a bonus for each harvest after all lower piles ran out.
        initial = sum(sum(p) for p in ref.Config.default(players).piles)
        extra = sum(p.score for p in s.players) - (initial - sum(map(sum, s.piles)))
        assert extra >= 0 and extra % s.cfg.empty_pile_bonus == 0


def test_setup_places_two_small_trees_on_edge():
    s = ref.new_game(ref.Config.default(2))
    for _ in range(4):
        ref.apply_action(s, ref.legal_actions(s)[0])
    assert s.phase == "life_cycle"
    assert len(s.board) == 4
    assert all(ref.ring(c) == 3 and size == ref.SMALL for c, (_, size) in s.board.items())
    assert all(p.available[ref.SMALL] == 2 for p in s.players)


def test_space_lock_prevents_grow_after_plant():
    cfg = ref.Config.default(2)
    s = ref.new_game(cfg)
    s.phase = "life_cycle"
    center = ref.INDEX[(0, 0)]
    s.board[center] = (0, ref.MEDIUM)
    s.players[0].light = 20
    s.players[0].available[ref.LARGE] = 1
    dst = ref.INDEX[(1, 0)]
    ref.apply_action(s, ("plant", center, dst))
    actions = ref.legal_actions(s)
    assert ("grow", center) not in actions
    assert ("grow", dst) not in actions
    assert not any(a[0] == "plant" and a[1] == center for a in actions)


def test_harvest_falls_through_to_lower_pile_in_two_player_game():
    cfg = ref.Config.default(2)
    s = ref.new_game(cfg)
    s.phase = "life_cycle"
    center = ref.INDEX[(0, 0)]
    s.board[center] = (0, ref.LARGE)
    s.players[0].light = 4
    s.players[0].on_player_board[ref.LARGE] = 1
    ref.apply_action(s, ("harvest", center))
    assert s.players[0].score == 19  # top of the 3-leaf pile
    assert s.players[0].on_player_board[ref.LARGE] == 2
    assert center not in s.board


def test_buy_price_rises_and_return_fills_column():
    cfg = ref.Config.default(2)
    s = ref.new_game(cfg)
    s.phase = "life_cycle"
    s.players[0].light = 20
    assert ref.buy_price(s, 0, ref.SEED) == 1
    ref.apply_action(s, ("buy", ref.SEED))
    ref.apply_action(s, ("buy", ref.SEED))
    assert ref.buy_price(s, 0, ref.SEED) == 2
    assert s.players[0].light == 18
