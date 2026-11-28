// Tests for the AlphaZero parts: canonical rotation, encoding, PUCT search and
// the self-play pool.
#include <algorithm>
#include <random>
#include <set>
#include <vector>

#include "check.hpp"
#include "ps/az.hpp"

using namespace ps;

namespace {

State random_position(const RulesConfig& cfg, int steps, unsigned seed) {
  std::mt19937 rng(seed);
  ActionList list;
  State s = new_game(cfg);
  for (int i = 0; i < steps && s.phase != Phase::kGameOver; ++i) {
    legal_actions(s, cfg, list);
    const bool end = list.size == 1 || rng() % 4 == 0;
    apply_action(s, cfg, end ? list.items[list.size - 1] : list.items[rng() % (list.size - 1)]);
  }
  return s;
}

// The same position with the board rotated so that the sun is at position 0.
State rotated(const State& s) {
  const int rot = canonical_rotation(s);
  State r = s;
  r.cells.fill(kEmptyCell);
  r.occupied = r.locked = 0;
  for (int c = 0; c < kNumCells; ++c) {
    const int rc = rotate_cell(c, rot);
    r.cells[rc] = s.cells[c];
    if (s.occupied >> c & 1) r.occupied |= CellMask{1} << rc;
    if (s.locked >> c & 1) r.locked |= CellMask{1} << rc;
  }
  r.sun = 0;
  return r;
}

void test_rotation_tables() {
  for (int rot = 0; rot < kNumSunPositions; ++rot) {
    std::set<int> image;
    for (int c = 0; c < kNumCells; ++c) {
      image.insert(rotate_cell(c, rot));
      CHECK_EQ(kBoard.ring[rotate_cell(c, rot)], kBoard.ring[c]);
    }
    CHECK_EQ(static_cast<int>(image.size()), kNumCells);
    for (int a = 0; a < kNumActions; ++a)
      CHECK_EQ(from_canonical(to_canonical(static_cast<Action>(a), rot), rot), a);
  }
  // Rotating by the sun position moves that sun's shadow direction to sun 0.
  const int center = cell_index(kBoard, 0, 0);
  for (int sun = 0; sun < kNumSunPositions; ++sun)
    CHECK_EQ(rotate_cell(kBoard.shadow[sun][center][0], sun), kBoard.shadow[0][center][0]);
}

void test_rotated_positions_are_equivalent() {
  for (int n = 2; n <= 4; ++n) {
    const RulesConfig cfg = default_config(n);
    for (unsigned seed = 1; seed <= 40; ++seed) {
      const State s = random_position(cfg, static_cast<int>(seed) * 7, seed);
      if (s.phase == Phase::kGameOver) continue;
      const State r = rotated(s);
      const int rot = canonical_rotation(s);
      ActionList a, b;
      legal_actions(s, cfg, a);
      legal_actions(r, cfg, b);
      std::set<int> mapped, direct;
      for (int i = 0; i < a.size; ++i) mapped.insert(to_canonical(a.items[i], rot));
      for (int i = 0; i < b.size; ++i) direct.insert(b.items[i]);
      CHECK(mapped == direct);

      EncodedState es, er;
      encode_state(s, cfg, es.cells.data(), es.players.data(), es.global.data(), es.player_mask.data());
      encode_state(r, cfg, er.cells.data(), er.players.data(), er.global.data(), er.player_mask.data());
      CHECK(es.cells == er.cells);
      CHECK(es.players == er.players);
      CHECK(es.global == er.global);
    }
  }
}

void test_encoding_basics() {
  const RulesConfig cfg = default_config(3);
  State s = random_position(cfg, 30, 5);
  EncodedState e;
  encode_state(s, cfg, e.cells.data(), e.players.data(), e.global.data(), e.player_mask.data());
  CHECK(e.player_mask[0] == 1 && e.player_mask[2] == 1 && e.player_mask[3] == 0);
  CHECK(e.global[6] == 1.0f);  // 3 players
  // Every cell has exactly one piece slot set.
  for (int c = 0; c < kNumCells; ++c) {
    float sum = 0;
    for (int i = 0; i < 17; ++i) sum += e.cells[c * kCellFeatures + i];
    CHECK(sum == 1.0f);
  }
  // Seat 0 is the player to move.
  CHECK(e.players[1] == s.players[s.current_player].light / 20.0f);
  // Absent seat is all zero.
  for (int i = 0; i < kPlayerFeatures; ++i) CHECK(e.players[3 * kPlayerFeatures + i] == 0.0f);
}

// Uniform network: equal logits, every seat equally likely to win.
void deliver_uniform(AzSearch& search) {
  const int n = search.num_pending();
  std::vector<float> logits(static_cast<std::size_t>(n) * kNumActions, 0.0f);
  std::vector<float> values(static_cast<std::size_t>(n) * kMaxPlayers, 0.0f);
  for (int i = 0; i < n; ++i) {
    const int players = search.pending_state(i).num_players;
    for (int k = 0; k < players; ++k) values[i * kMaxPlayers + k] = 1.0f / players;
  }
  search.deliver(logits.data(), values.data());
}

void test_search_finds_winning_harvest() {
  const RulesConfig cfg = default_config(2);
  State s = new_game(cfg);
  s.phase = Phase::kLifeCycle;
  s.round = static_cast<std::uint8_t>(cfg.num_rounds() - 1);
  s.sun = static_cast<std::uint8_t>(s.round % kNumSunPositions);
  s.players[0].light = 4;
  const int center = cell_index(kBoard, 0, 0);
  --s.players[0].on_player_board[kLarge];
  put_piece(s, center, 0, kLarge);
  s.players[1].score = 10;

  for (int leaves : {1, 8}) {
    AzConfig ac;
    ac.simulations = 200;
    AzSearch search(ac, 3);
    search.set_root(s, cfg);
    CHECK(search.has_choice());
    while (search.root_visits() < ac.simulations) {
      if (search.collect(leaves, ac.simulations) > 0) deliver_uniform(search);
    }
    CHECK_EQ(search.choose(0.0), harvest_action(center));
    const std::vector<double> wc = search.win_chances();
    // New leaves get the network's 50% once, so the mean stays a bit below 1.
    CHECK(wc.size() == 2 && wc[0] > 0.9);
    float total = 0;
    for (const auto& [a, p] : search.visit_policy()) total += p;
    CHECK(std::abs(total - 1.0f) < 1e-4f);
  }
}

void test_selfplay_pool() {
  SelfPlayConfig pc;
  pc.parallel_games = 4;
  pc.player_counts = {2, 3, 4};
  pc.search.simulations = 12;
  pc.leaves_per_game = 2;
  SelfPlayPool pool(pc);
  for (int step = 0; step < 200000 && pool.games_finished() < 6; ++step) {
    const int b = pool.prepare();
    std::vector<float> cells(static_cast<std::size_t>(b) * kNumCells * kCellFeatures);
    std::vector<float> players(static_cast<std::size_t>(b) * kMaxPlayers * kPlayerFeatures);
    std::vector<float> global(static_cast<std::size_t>(b) * kGlobalFeatures);
    std::vector<float> mask(static_cast<std::size_t>(b) * kMaxPlayers);
    pool.encode_pending(cells.data(), players.data(), global.data(), mask.data());
    std::vector<float> logits(static_cast<std::size_t>(b) * kNumActions, 0.0f);
    std::vector<float> values(static_cast<std::size_t>(b) * kMaxPlayers, 0.0f);
    for (int i = 0; i < b; ++i) {
      int present = 0;
      for (int k = 0; k < kMaxPlayers; ++k) present += mask[i * kMaxPlayers + k] > 0;
      for (int k = 0; k < present; ++k) values[i * kMaxPlayers + k] = 1.0f / present;
    }
    pool.deliver(logits.data(), values.data());
  }
  CHECK(pool.games_finished() >= 6);
  const std::vector<TrainingSample> samples = pool.take_samples();
  CHECK(!samples.empty());
  for (const TrainingSample& t : samples) {
    float policy = 0, wins = 0;
    for (const auto& [a, p] : t.policy) {
      policy += p;
      CHECK(a < kNumActions);
    }
    for (int k = 0; k < t.state.num_players; ++k) wins += t.win_share[k];
    CHECK(std::abs(policy - 1.0f) < 1e-4f);
    CHECK(std::abs(wins - 1.0f) < 1e-4f);
    // Policy actions are legal in the canonical frame of the position.
    const RulesConfig cfg = default_config(t.state.num_players);
    ActionList list;
    legal_actions(t.state, cfg, list);
    std::set<int> legal;
    for (int i = 0; i < list.size; ++i) legal.insert(to_canonical(list.items[i], canonical_rotation(t.state)));
    for (const auto& [a, p] : t.policy) CHECK(legal.count(a) == 1);
  }
  CHECK(pool.take_samples().empty());
}

}  // namespace

int main() {
  test_rotation_tables();
  test_rotated_positions_are_equivalent();
  test_encoding_basics();
  test_search_finds_winning_harvest();
  test_selfplay_pool();
  return TEST_MAIN_RESULT();
}
