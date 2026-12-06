import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import heuristics  # noqa: E402
from heuristics.definitions import HEURISTICS  # noqa: E402
from tools import tournament  # noqa: E402
from tools.bots import make_bot, ps_engine  # noqa: E402


def play(spec_a: str, spec_b: str, seed: int = 1) -> ps_engine.Game:
    bots = [make_bot(spec_a, seed), make_bot(spec_b, seed + 1)]
    game = ps_engine.Game(2)
    while game.phase != "game_over":
        game.apply(bots[game.current_player].choose(game))
    return game


def test_all_defined_heuristics_load():
    for name in HEURISTICS:
        h = heuristics.get(name)
        if h.is_linear:
            assert len(h.weights) == ps_engine.MAX_ROUNDS
            assert all(len(row) == len(ps_engine.FEATURE_NAMES) for row in h.weights)


def test_numbers_pairs_and_keyframes():
    HEURISTICS["_test"] = {
        "tokens": 2.0,
        "light": (1.0, 0.0),
        "seeds_on_board": {1: 0.8, 12: 0.8, 14: 0.4, 15: 0.0},
    }
    try:
        h = heuristics.get("_test")
        i = {name: heuristics.FEATURES.index(name) for name in ("tokens", "light", "seeds_on_board")}
        at = lambda r, name: h.weights_at_round(r)[i[name]]  # noqa: E731
        assert all(at(r, "tokens") == 2.0 for r in range(1, 19))
        assert at(1, "light") == 1.0 and at(18, "light") == 0.0
        assert at(10, "light") == pytest.approx(1 - 9 / 17)
        assert at(1, "seeds_on_board") == at(12, "seeds_on_board") == 0.8
        assert at(13, "seeds_on_board") == pytest.approx(0.6)
        assert at(14, "seeds_on_board") == pytest.approx(0.4)
        assert at(15, "seeds_on_board") == at(18, "seeds_on_board") == 0.0
        # Table rows are indexed by rounds left: row 0 = last round. The extra
        # rounds of a 24-round game use the round-1 weights.
        assert h.weights[0][i["light"]] == 0.0
        assert h.weights[17][i["light"]] == 1.0
        assert h.weights[23][i["seeds_on_board"]] == 0.8
    finally:
        del HEURISTICS["_test"]


def test_weights_as_functions_of_t():
    HEURISTICS["_test_t"] = {"tokens": lambda t: min(1, 1.6 * t), "light": lambda t: 1 if t <= 0.8 else 0.8}
    try:
        h = heuristics.get("_test_t")
        i_tokens = heuristics.FEATURES.index("tokens")
        i_light = heuristics.FEATURES.index("light")
        assert h.weights_at_round(1)[i_tokens] == 0.0
        assert h.weights_at_round(5)[i_tokens] == pytest.approx(1.6 * 4 / 17)
        assert h.weights_at_round(12)[i_tokens] == 1.0
        assert heuristics.game_time(14) == pytest.approx(13 / 17)  # 0.76 <= 0.8
        assert h.weights_at_round(14)[i_light] == 1.0
        assert h.weights_at_round(15)[i_light] == 0.8
    finally:
        del HEURISTICS["_test_t"]


@pytest.mark.parametrize("weight", [{}, {0: 1.0}, {19: 1.0}, (1.0, 2.0, 3.0), "high"])
def test_invalid_weights_are_rejected(weight):
    HEURISTICS["_bad_weight"] = {"tokens": weight}
    try:
        with pytest.raises(ValueError):
            heuristics.get("_bad_weight")
    finally:
        del HEURISTICS["_bad_weight"]


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError):
        heuristics.get("does_not_exist")
    HEURISTICS["_bad"] = {"no_such_feature": 1.0}
    try:
        with pytest.raises(ValueError):
            heuristics.get("_bad")
    finally:
        del HEURISTICS["_bad"]
    with pytest.raises(ValueError):
        make_bot("mcts:100:eval=example_function", 1)  # Python functions: greedy only
    with pytest.raises(ValueError):
        make_bot("nonsense", 1)


@pytest.mark.parametrize("spec", [
    "greedy:basic",
    "greedy:example_function",
    "mcts:100:eval=basic:rounds=0",
    "mcts:100:eval=basic:rounds=2",
    "mcts:50:eval=basic:greedy=0.3",
])
def test_bot_specs_play_full_games(spec):
    game = play(spec, "random")
    assert game.phase == "game_over"


def test_pairwise_results():
    g = {"seats": ["a", "b", "c"], "scores": [30, 20, 20], "winners": [0]}
    assert sorted(tournament.pairwise(g)) == [("a", "b", 1.0), ("a", "c", 1.0), ("b", "c", 0.5)]
    tie = {"seats": ["a", "b"], "scores": [25, 25], "winners": [1]}  # tie-break on pieces
    assert tournament.pairwise(tie) == [("a", "b", 0.0)]
    shared = {"seats": ["a", "b"], "scores": [25, 25], "winners": [0, 1]}
    assert tournament.pairwise(shared) == [("a", "b", 0.5)]


def test_elo_fit():
    # b wins 75% against a: about +191 Elo (400 * log10(3)).
    games = [{"seats": ["a", "b"], "scores": [0, 1], "winners": [1]}] * 300 + \
            [{"seats": ["a", "b"], "scores": [1, 0], "winners": [0]}] * 100
    elo = tournament.fit_elo(["a", "b"], games, "a", 1000)
    assert elo["a"] == pytest.approx(1000)
    assert elo["b"] == pytest.approx(1000 + 400 * 0.4771, abs=5)

    # Ratings are consistent across three players: a < b < c.
    games3 = games + [{"seats": ["b", "c"], "scores": [0, 1], "winners": [1]}] * 300 + \
             [{"seats": ["b", "c"], "scores": [1, 0], "winners": [0]}] * 100
    elo3 = tournament.fit_elo(["a", "b", "c"], games3, "a", 1000)
    assert elo3["a"] < elo3["b"] < elo3["c"]


def test_make_jobs_rotates_seats():
    jobs = tournament.make_jobs(["x", "y", "z"], 2, 4, 1, 3)
    assert len(jobs) == 3 * 4
    xy = [j[0] for j in jobs if set(j[0]) == {"x", "y"}]
    assert xy.count(["x", "y"]) == xy.count(["y", "x"]) == 2


def test_make_jobs_pairs_random_openings():
    jobs = tournament.make_jobs(["x", "y", "z"], 3, 6, 1, 3, opening_moves=3)
    assert [j[3] for j in jobs] == [3] * 6
    seeds = [j[4] for j in jobs]  # one opening per round of 3 rotations
    assert seeds[0] == seeds[1] == seeds[2] != seeds[3] == seeds[4] == seeds[5]
    assert sorted(j[0][0] for j in jobs[:3]) == ["x", "y", "z"]


def test_random_opening_plays_setup_moves():
    game = ps_engine.Game(3, 1)
    tournament.random_opening(game, 3, 5)
    other = ps_engine.Game(3, 1)
    tournament.random_opening(other, 3, 5)
    assert game.legal_actions() == other.legal_actions()  # same seed, same opening
    assert game.current_player == 0 and game.phase == "setup"


def test_table_jobs_are_mixed_and_balanced():
    specs = [f"b{i}" for i in range(7)]
    jobs = tournament.make_table_jobs(specs, 4, 70, 1, 3, opening_moves=4)
    assert len(jobs) == 70 * 4
    for t in range(70):
        round_ = jobs[4 * t:4 * t + 4]
        assert len(set(round_[0][0])) == 4  # four different bots at a table
        assert len({j[4] for j in round_}) == 1  # one opening per table
        assert sorted(j[0][0] for j in round_) == sorted(round_[0][0])  # every bot in seat 0 once
    counts = [sum(j[0].count(s) for j in jobs[::4]) for s in specs]
    assert max(counts) - min(counts) <= 2  # 70 * 4 / 7 = 40 tables per bot


def test_expand_specs_globs_checkpoints(tmp_path):
    for i in (20, 40):
        (tmp_path / f"iter_{i:05d}.pt").write_bytes(b"")
    specs = tournament.expand_specs([f"az:{tmp_path}/iter_*.pt:sims=8", "random"])
    assert specs == [f"az:{tmp_path}/iter_00020.pt:sims=8", f"az:{tmp_path}/iter_00040.pt:sims=8", "random"]
    with pytest.raises(ValueError):
        tournament.expand_specs([f"az:{tmp_path}/none_*.pt"])


def test_tournament_resumes_from_game_log(tmp_path, monkeypatch, capsys):
    out = tmp_path / "t.json"
    argv = ["tournament", "random", "greedy:basic", "mcts:20", "--players", "3", "--tables", "2",
            "--no-reference", "--workers", "1", "--bootstrap", "5", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    tournament.main()
    log = tmp_path / "t.games.jsonl"
    lines = log.read_text().splitlines()
    assert len(lines) == 1 + 6 and json.loads(out.read_text())["games"]
    log.write_text("\n".join(lines[:4]) + "\n" + lines[4][:10])  # interrupted mid-write
    tournament.main()
    assert "resuming: 3 of 6" in capsys.readouterr().err
    rest = log.read_text().splitlines()[1:]
    assert rest[3] == lines[4][:10]  # the cut-off line stays alone on its line
    records = [json.loads(x) for i, x in enumerate(rest) if i != 3]
    assert sorted(r["job"] for r in records) == list(range(6))
    monkeypatch.setattr(sys, "argv", argv[:-1] + [str(tmp_path / "x.json"), "--seed", "2"])
    (tmp_path / "x.games.jsonl").write_text(lines[0] + "\n")  # header of other settings
    with pytest.raises(SystemExit):
        tournament.main()
