"""Plays random games in the C++ engine and the Python reference in lockstep and
compares legal actions and the full state after every step."""

import random

import pytest

import ps_engine
import ps_reference as ref


def make_pair(players: int, revolutions: int, shadow_restriction: bool):
    cfg = ref.Config.default(players)
    cfg.revolutions = revolutions
    cfg.shadow_restriction = shadow_restriction
    return ps_engine.Game(players, revolutions, shadow_restriction), ref.new_game(cfg)


def assert_same_state(game: ps_engine.Game, s: ref.State) -> None:
    assert game.phase == s.phase
    assert game.round == s.round
    assert game.sun == s.sun
    assert game.first_player == s.first_player
    assert game.current_player == s.current
    assert game.turns_done == s.turns_done
    assert set(game.locked()) == s.locked

    cells = game.cells()
    assert {c: piece for c, piece in enumerate(cells) if piece is not None} == s.board

    for i, p in enumerate(s.players):
        cp = game.player(i)
        assert cp["light"] == p.light, f"player {i} light"
        assert cp["on_player_board"] == p.on_player_board, f"player {i} player board"
        assert cp["available"] == p.available, f"player {i} available"
        assert cp["score"] == p.score, f"player {i} score"

    taken = [len(full) - len(left) for full, left in zip(s.cfg.piles, s.piles)]
    assert game.pile_taken == taken


def play_lockstep(game, s, rng: random.Random, end_turn_weight: float) -> int:
    steps = 0
    while s.phase != "game_over":
        cpp_actions = game.legal_actions()
        described = [ps_engine.describe_action(a) for a in cpp_actions]
        assert sorted(described) == sorted(ref.legal_actions(s)), f"step {steps}"

        non_end = [a for a, d in zip(cpp_actions, described) if d != ("end",)]
        if non_end and rng.random() > end_turn_weight:
            action = rng.choice(non_end)
        else:
            action = rng.choice(cpp_actions)
        game.apply(action)
        ref.apply_action(s, ps_engine.describe_action(action))
        assert_same_state(game, s)
        steps += 1

    assert game.legal_actions() == []
    assert game.final_scores() == ref.final_scores(s)
    assert game.winners() == ref.winners(s)
    return steps


@pytest.mark.parametrize("players", [2, 3, 4])
@pytest.mark.parametrize("end_turn_weight", [0.05, 0.3])
def test_lockstep_standard(players, end_turn_weight):
    rng = random.Random(1000 * players + int(end_turn_weight * 100))
    for _ in range(15):
        game, s = make_pair(players, 3, False)
        play_lockstep(game, s, rng, end_turn_weight)


@pytest.mark.parametrize("players", [2, 4])
def test_lockstep_advanced(players):
    rng = random.Random(7 + players)
    for _ in range(10):
        game, s = make_pair(players, 4, True)
        play_lockstep(game, s, rng, 0.05)


def test_games_reach_interesting_states():
    """Guards against a test that silently only plays trivial games."""
    rng = random.Random(3)
    harvested = 0
    discarded = False
    for _ in range(10):
        game, s = make_pair(2, 3, False)
        play_lockstep(game, s, rng, 0.05)
        harvested += sum(game.pile_taken)
        discarded |= any(
            sum(game.player(i)["on_player_board"]) + sum(game.player(i)["available"])
            + sum(1 for c in game.cells() if c and c[0] == i) < 20
            for i in range(2)
        )
    assert harvested > 10
    assert discarded
