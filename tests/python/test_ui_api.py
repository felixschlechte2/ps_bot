import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ui.server import create_app  # noqa: E402
from ui.session import Session, Settings  # noqa: E402


@pytest.fixture
def client():
    return TestClient(create_app(Session(seed=0)))


def new_game(client, seats, **kwargs):
    res = client.post("/api/new", json={"num_players": len(seats), "seats": seats, **kwargs})
    assert res.status_code == 200
    return res.json()


def test_index_and_static_files(client):
    assert client.get("/").status_code == 200
    for name in ("app.js", "de.js", "style.css"):
        assert client.get(f"/static/{name}").status_code == 200


def test_state_shape(client):
    s = new_game(client, ["human", "random", "random"])
    assert s["phase"] == "setup"
    assert len(s["cells"]) == 37
    assert len(s["players"]) == 3
    assert all(a["kind"] == "setup" for a in s["legal"])
    assert sum(c["leaves"] == 1 for c in s["cells"]) == 18
    assert s["current_seat"] == "human"
    assert not s["can_undo"]


def test_human_action_and_illegal_action(client):
    s = new_game(client, ["human", "human"])
    first = s["legal"][0]
    s = client.post("/api/action", json={"action": first["id"]}).json()
    assert s["log"][0]["kind"] == "setup"
    assert s["current_player"] == 1

    occupied = first["id"]  # the same space is no longer free
    res = client.post("/api/action", json={"action": occupied})
    assert res.status_code == 400


def test_bot_step_only_on_bot_turn(client):
    new_game(client, ["human", "random"])
    assert client.post("/api/bot_step").status_code == 400


def test_full_bot_game_and_undo_to_human(client):
    s = new_game(client, ["random", "random"])
    while s["phase"] != "game_over":
        s = client.post("/api/bot_step").json()
    assert s["winners"]
    assert all(p["final_score"] >= p["score"] for p in s["players"])

    n = len(s["log"])
    s = client.post("/api/undo", json={"to_human": True}).json()
    assert len(s["log"]) == n - 1  # no human seat: undo one action


def test_undo_returns_decision_to_human(client):
    s = new_game(client, ["human", "random"])
    s = client.post("/api/action", json={"action": s["legal"][0]["id"]}).json()
    s = client.post("/api/bot_step").json()  # bot places its first tree
    assert len(s["log"]) == 2
    s = client.post("/api/undo", json={"to_human": True}).json()
    assert len(s["log"]) == 0
    assert s["current_seat"] == "human"


def test_save_and_load_roundtrip(client):
    s = new_game(client, ["random", "random", "random", "random"], revolutions=4,
                 shadow_restriction=True)
    for _ in range(60):
        s = client.post("/api/bot_step").json()
    saved = client.get("/api/save").json()
    assert saved["settings"]["revolutions"] == 4

    other = TestClient(create_app(Session(Settings())))
    loaded = other.post("/api/load", json=saved).json()
    for key in ("cells", "players", "piles", "round", "sun", "legal", "log"):
        assert loaded[key] == s[key], key


def test_invalid_settings_rejected(client):
    res = client.post("/api/new", json={"num_players": 2, "seats": ["human"]})
    assert res.status_code == 400
    res = client.post("/api/new", json={"num_players": 5, "seats": ["human"] * 5})
    assert res.status_code == 400


def test_mcts_seat_plays_and_reports_analysis(client):
    s = new_game(client, ["mcts", "random"], mcts_iterations=200)
    while s["phase"] == "setup" or s["current_seat"] != "mcts":
        s = client.post("/api/bot_step").json()
    while s["current_seat"] == "mcts":
        s = client.post("/api/bot_step").json()
    turn = s["last_bot_turn"]
    assert turn["player"] == 0
    assert turn["decisions"][-1]["chosen"]["kind"] == "end"
    for d in turn["decisions"]:
        assert d["top"] and all({"kind", "visits", "value", "size"} <= c.keys() for c in d["top"])
        assert d["iterations"] in (0, 200)

    res = client.post("/api/new", json={"num_players": 2, "seats": ["mcts", "mcts"], "mcts_iterations": 5})
    assert res.status_code == 400


def test_win_chances_from_bot_and_analysis(client):
    s = new_game(client, ["human", "mcts"], mcts_iterations=300)
    assert s["win_chances"] is None
    while s["phase"] == "setup":
        s = client.post("/api/action", json={"action": s["legal"][0]["id"]}).json() \
            if s["current_seat"] == "human" else client.post("/api/bot_step").json()
    s = client.post("/api/analyse").json()
    wc = s["win_chances"]
    assert wc["source"] == "analysis" and wc["player"] == s["current_player"]
    assert len(wc["values"]) == 2 and sum(wc["values"]) == pytest.approx(1, abs=0.01)
    assert wc["top"] and wc["move"] == len(s["log"])

    s = client.post("/api/undo", json={"to_human": True}).json()
    assert s["win_chances"] is None


def test_az_seat(client, tmp_path):
    import torch

    from alphazero.model import ModelConfig, PsNet, save_checkpoint

    res = client.post("/api/new", json={"num_players": 2, "seats": ["human", "az"],
                                        "az_checkpoint": str(tmp_path / "missing.pt")})
    assert res.status_code == 400

    torch.manual_seed(0)
    path = str(tmp_path / "net.pt")
    save_checkpoint(path, PsNet(ModelConfig(d_model=32, layers=1, heads=2, ff=64, plant_dim=16)))
    s = new_game(client, ["az", "random"], az_checkpoint=path, az_simulations=16)
    while s["current_seat"] != "human" and s["phase"] != "game_over" and len(s["log"]) < 40:
        s = client.post("/api/bot_step").json()
    turn = s["last_bot_turn"]
    assert turn and all(d["top"] for d in turn["decisions"])


def test_player_names(client):
    s = new_game(client, ["human", "mcts", "random"], names=[" Felix ", "", "Zufall"], mcts_iterations=10)
    assert s["settings"]["names"] == ["Felix", "", "Zufall"]
    saved = client.get("/api/save").json()
    assert saved["settings"]["names"] == ["Felix", "", "Zufall"]
    assert client.post("/api/load", json=saved).json()["settings"]["names"] == ["Felix", "", "Zufall"]
    # old saves without names still load
    del saved["settings"]["names"]
    assert client.post("/api/load", json=saved).json()["settings"]["names"] == []
    assert new_game(client, ["human", "mcts"])["settings"]["names"] == []
    for bad in (["only one"], ["a" * 21, "b"]):
        res = client.post("/api/new", json={"num_players": 2, "seats": ["human", "mcts"], "names": bad})
        assert res.status_code == 400
