import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import ps_engine  # noqa: E402
from alphazero.bot import AzBot  # noqa: E402
from alphazero.model import (  # noqa: E402
    Evaluator, ModelConfig, PsNet, load_checkpoint, policy_loss, save_checkpoint, score_loss, value_loss,
)
from alphazero.replay import ReplayBuffer  # noqa: E402
from alphazero.selfplay import BatchBuffers, play_games  # noqa: E402

TINY = ModelConfig(d_model=32, layers=1, heads=2, ff=64, plant_dim=16)


def uniform_evaluator(cells, players, glob, mask):
    wins = (mask / mask.sum(1, keepdims=True)).astype(np.float32)
    return np.zeros((len(mask), ps_engine.NUM_ACTIONS), np.float32), wins


def selfplay_samples(games=4, players=(2, 3)):
    pool = ps_engine.SelfPlayPool(parallel_games=4, player_counts=list(players), simulations=8)
    return play_games(pool, uniform_evaluator, games, BatchBuffers(16))


def test_model_outputs_and_masking():
    torch.manual_seed(0)
    model = PsNet(TINY)
    ev = Evaluator(model)
    b = 5
    cells = np.random.rand(b, ps_engine.NUM_CELLS, ps_engine.CELL_FEATURES).astype(np.float32)
    players = np.random.rand(b, 4, ps_engine.PLAYER_FEATURES).astype(np.float32)
    glob = np.random.rand(b, ps_engine.GLOBAL_FEATURES).astype(np.float32)
    mask = np.array([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]], np.float32)
    policy, wins = ev(cells, players, glob, mask)
    assert policy.shape == (b, ps_engine.NUM_ACTIONS)
    assert np.allclose(wins.sum(1), 1.0, atol=1e-5)
    assert np.all(wins[mask == 0] == 0)
    # Absent seats do not influence the output.
    players2 = players.copy()
    players2[0, 2:] = 123.0
    policy2, wins2 = ev(cells, players2, glob, mask)
    assert np.allclose(policy[0], policy2[0], atol=1e-4) and np.allclose(wins[0], wins2[0], atol=1e-5)


def test_replay_buffer_roundtrip(tmp_path):
    samples = selfplay_samples()
    buffer = ReplayBuffer(capacity=500, seed=1)
    n = buffer.add(samples)
    assert n == len(samples["revolutions"]) and buffer.size == min(n, 500)
    batch = buffer.sample(32, "cpu")
    assert batch["cells"].shape == (32, ps_engine.NUM_CELLS, ps_engine.CELL_FEATURES)
    assert torch.allclose(batch["policy"].sum(1), torch.ones(32), atol=1e-2)
    assert torch.allclose(batch["win"].sum(1), torch.ones(32), atol=1e-5)
    path = str(tmp_path / "replay.npz")
    buffer.save(path)
    other = ReplayBuffer(capacity=500)
    other.load(path)
    assert other.size == buffer.size and other.total_added == buffer.total_added
    assert np.array_equal(other.states[:other.size], buffer.states[ring_order(buffer)])
    assert np.array_equal(other.sample(8, "cpu", recent=8)["cells"], buffer.sample(8, "cpu", recent=8)["cells"])


def ring_order(buffer):
    """Indices of the stored positions, oldest first."""
    return (buffer.next - buffer.size + np.arange(buffer.size)) % buffer.capacity


def test_loading_into_smaller_buffer_keeps_newest(tmp_path):
    samples = selfplay_samples()
    n = len(samples["revolutions"])
    buffer = ReplayBuffer(capacity=n // 2 + 7)  # wraps around
    buffer.add(samples)
    path = str(tmp_path / "replay.npz")
    buffer.save(path)
    small = ReplayBuffer(capacity=40)
    small.load(path)
    newest = ring_order(buffer)[-40:]
    assert small.size == 40 and small.next == 0
    assert np.array_equal(small.states, buffer.states[newest])
    assert np.array_equal(small.policy_actions, buffer.policy_actions[newest])
    assert np.array_equal(small.sample(5, "cpu", recent=5)["policy"], buffer.sample(5, "cpu", recent=5)["policy"])
    small.add(samples)  # keeps working as a ring buffer
    assert small.size == 40


def test_previous_snapshot(tmp_path):
    from alphazero.train import previous_snapshot

    (tmp_path / "checkpoints").mkdir()
    assert previous_snapshot(str(tmp_path), 20) == ""
    for i in (20, 40, 60):
        (tmp_path / "checkpoints" / f"iter_{i:05d}.pt").write_bytes(b"")
    assert previous_snapshot(str(tmp_path), 60).endswith("iter_00040.pt")
    assert previous_snapshot(str(tmp_path), 80).endswith("iter_00060.pt")
    assert previous_snapshot(str(tmp_path), 20) == ""


def test_ring_buffer_wraps():
    samples = selfplay_samples()
    n = len(samples["revolutions"])
    buffer = ReplayBuffer(capacity=n // 2 + 1)
    buffer.add(samples)
    assert buffer.size == buffer.capacity and buffer.total_added == n


def test_training_reduces_loss_on_fixed_batch():
    torch.manual_seed(0)
    buffer = ReplayBuffer(capacity=5000, seed=2)
    buffer.add(selfplay_samples(games=4))
    batch = buffer.sample(64, "cpu")
    model = PsNet(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    def loss():
        policy, win_logits, score = model(batch["cells"], batch["players"], batch["glob"], batch["mask"])
        return (policy_loss(policy, batch["policy"]) + value_loss(win_logits, batch["win"], batch["mask"])
                + score_loss(score, batch["score"], batch["mask"]))

    start = loss().item()
    for _ in range(60):
        opt.zero_grad()
        lv = loss()
        lv.backward()
        opt.step()
    assert loss().item() < 0.7 * start


def test_checkpoint_and_bot_play_full_game(tmp_path):
    torch.manual_seed(0)
    path = str(tmp_path / "net.pt")
    save_checkpoint(path, PsNet(TINY), iteration=3)
    model, data = load_checkpoint(path)
    assert data["iteration"] == 3 and model.config == TINY
    for players in (2, 4):
        bots = [AzBot(path, seed=i + 1, simulations=12, leaves=4, threads=0) for i in range(players)]
        game = ps_engine.Game(players)
        while game.phase != "game_over":
            action = bots[game.current_player].choose(game)
            assert action in game.legal_actions()
            game.apply(action)


def test_bot_spec():
    from tools.bots import make_bot

    with pytest.raises(ValueError):
        make_bot("az:does/not/exist.pt", 1)


def test_playout_cap_randomization_records_only_full_searches():
    pool = ps_engine.SelfPlayPool(parallel_games=4, player_counts=[2], simulations=16, fast_simulations=4,
                                  full_search_prob=0.25, seed=5)
    samples = play_games(pool, uniform_evaluator, 6, BatchBuffers(16))
    n = len(samples["revolutions"])
    assert 0 < n < 0.5 * pool.decisions  # about a quarter of all decisions
    assert np.allclose(samples["search_value"][:, :2].sum(1), 1.0, atol=1e-3)


def test_value_target_mixes_result_and_search():
    samples = selfplay_samples()
    buffer = ReplayBuffer(capacity=5000, seed=3)
    buffer.add(samples)
    pure = buffer.sample(64, "cpu", q_weight=0.0)
    buffer.rng = np.random.default_rng(3)
    buffer.sample(64, "cpu", q_weight=0.0)  # advance like above
    mixed = buffer.sample(64, "cpu", q_weight=1.0)
    assert torch.allclose(pure["win"].sum(1), torch.ones(64), atol=1e-4)
    assert torch.allclose(mixed["win"].sum(1), torch.ones(64), atol=1e-2)


def test_pipelined_selfplay_with_two_pools():
    from alphazero.selfplay import play_games_pipelined

    class Async:
        submit = staticmethod(lambda *arrays: uniform_evaluator(*arrays))
        result = staticmethod(lambda handle: handle)

    pools = [ps_engine.SelfPlayPool(parallel_games=3, player_counts=[2, 4], simulations=8, seed=s) for s in (1, 2)]
    samples = play_games_pipelined(pools, Async(), 6, [BatchBuffers(8), BatchBuffers(8)])
    n = len(samples["revolutions"])
    offsets = samples["policy_offsets"]
    assert len(offsets) == n + 1 and offsets[-1] == len(samples["policy_actions"])
    assert np.all(np.diff(offsets) > 0)
    assert sum(p.games_finished for p in pools) >= 6


def test_teacher_games_format():
    from alphazero.bootstrap import teacher_game, to_samples

    games = [teacher_game(("mcts:60:eval=v1:rounds=1", seed, players, 3, 5)) for seed, players in [(1, 2), (2, 3)]]
    samples = to_samples(games)
    buffer = ReplayBuffer(capacity=5000)
    n = buffer.add(samples)
    assert n == sum(len(g["policy"]) for g in games) > 0
    batch = buffer.sample(16, "cpu", q_weight=0.5)
    assert torch.allclose(batch["policy"].sum(1), torch.ones(16), atol=1e-2)
    assert torch.allclose(batch["win"].sum(1), torch.ones(16), atol=1e-2)


def test_game_records_and_stats():
    from alphazero.metrics import game_stats

    pool = ps_engine.SelfPlayPool(parallel_games=4, player_counts=[2, 3], simulations=6, seed=9)
    play_games(pool, uniform_evaluator, 6, BatchBuffers(8))
    records = pool.take_game_records()
    assert len(records["players"]) >= 6 and pool.positions_evaluated > 0
    stats = game_stats(records)
    for n in set(records["players"].tolist()):
        p = f"selfplay_{n}p_"
        assert stats[p + "games"] > 0 and stats[p + "winner_score"] >= stats[p + "loser_score"]
        assert 0 <= stats[p + "start_player_wins"] <= 1
    assert len(pool.take_game_records()["players"]) == 0


def test_prediction_metrics_on_newest_positions():
    from alphazero.metrics import prediction_metrics

    buffer = ReplayBuffer(capacity=5000)
    n = buffer.add(selfplay_samples())
    batch = buffer.sample(1024, "cpu", recent=50)
    assert batch["cells"].shape[0] == min(50, n)
    m = prediction_metrics(PsNet(TINY).eval(), batch)
    assert 0 <= m["val_policy_top1"] <= 1 and m["val_policy_kl"] >= -1e-3 and m["val_value_brier"] >= 0


def test_evaluation_against_reference_and_v1(tmp_path):
    from alphazero.train import evaluate

    path, previous = str(tmp_path / "net.pt"), str(tmp_path / "prev.pt")
    save_checkpoint(path, PsNet(TINY))
    save_checkpoint(previous, PsNet(TINY))
    record = evaluate(path, games=2, simulations=4, seed=1, player_counts=[2, 3],
                      opponents={"v1": "mcts:30:eval=v1:rounds=1"}, previous=previous)
    for n in (2, 3):  # rounded up to whole rounds (each opening in every seat)
        assert record[f"eval_{n}p_games"] == n and f"eval_{n}p_elo" in record
        assert record[f"eval_{n}p_v1_games"] == n
        assert record[f"eval_{n}p_v1_elo_diff_low"] <= record[f"eval_{n}p_v1_elo_diff_high"]
        assert record[f"eval_{n}p_prev_games"] == n and f"eval_{n}p_prev_elo_diff" in record


def test_evaluation_only_against_previous_snapshot(tmp_path):
    from alphazero.train import evaluate

    path, previous = str(tmp_path / "net.pt"), str(tmp_path / "prev.pt")
    save_checkpoint(path, PsNet(TINY))
    save_checkpoint(previous, PsNet(TINY))
    record = evaluate(path, games=2, simulations=4, seed=1, player_counts=[2],
                      opponents={"v1": "mcts:30:eval=v1:rounds=1"}, previous=previous, prev_games=3, fixed=False)
    assert record["eval_2p_prev_games"] == 4  # 3 rounded up to whole rounds
    assert "eval_2p_elo" not in record and "eval_2p_v1_games" not in record
    # without a previous snapshot the fixed opponents are always played
    record = evaluate(path, games=2, simulations=4, seed=1, player_counts=[2], fixed=False)
    assert record["eval_2p_games"] == 2


def test_random_openings_make_az_games_differ(tmp_path):
    """The az bot is deterministic and the game has no chance elements: the
    same opening repeats the game exactly, different openings do not."""
    from tools import tournament

    path = str(tmp_path / "net.pt")
    save_checkpoint(path, PsNet(TINY))
    a, b = f"az:{path}:sims=4", f"az:{path}:sims=4:c_puct=2"
    plain = [tournament.play_game(([a, b], seed, 1)) for seed in (1, 2)]
    assert plain[0]["scores"] == plain[1]["scores"]  # bot seeds change nothing
    same = [tournament.play_game(([a, b], seed, 1, 2, 7)) for seed in (1, 2)]
    assert same[0]["scores"] == same[1]["scores"]
    openings = {tuple(tournament.play_game(([a, b], 1, 1, 2, s))["scores"]) for s in range(6)}
    assert len(openings) > 1
