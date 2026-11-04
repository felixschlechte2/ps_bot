#include <algorithm>
#include <random>

#include "check.hpp"
#include "ps/mcts.hpp"

using namespace ps;

namespace {

const int kCenter = cell_index(kBoard, 0, 0);

bool is_legal(const State& s, const RulesConfig& cfg, Action a) {
  ActionList list;
  legal_actions(s, cfg, list);
  return std::find(list.items.begin(), list.items.begin() + list.size, a) !=
         list.items.begin() + list.size;
}

// Plays random actions until the life cycle phase of round `round`.
State random_position(const RulesConfig& cfg, int round, unsigned seed) {
  std::mt19937 rng(seed);
  ActionList list;
  State s = new_game(cfg);
  while (s.phase != Phase::kGameOver && (s.phase == Phase::kSetup || s.round < round)) {
    legal_actions(s, cfg, list);
    const bool end = list.size == 1 || rng() % 3 == 0;
    apply_action(s, cfg, end ? list.items[list.size - 1] : list.items[rng() % (list.size - 1)]);
  }
  return s;
}

void test_rewards() {
  const RulesConfig cfg = default_config(3);
  State s = new_game(cfg);
  s.phase = Phase::kGameOver;
  s.players[0].score = 20;
  s.players[1].score = 20;
  const MctsConfig win_only;
  Rewards r = terminal_rewards(s, cfg, win_only);
  CHECK(r[0] == 0.5f && r[1] == 0.5f && r[2] == 0.0f);

  MctsConfig margin;
  margin.score_weight = 1.0;
  margin.score_scale = 20.0;
  r = terminal_rewards(s, cfg, margin);
  CHECK(r[0] == 0.5f);   // margin 0 to the best opponent
  CHECK(r[2] == 0.0f);   // 20 behind: clamped to the minimum
}

void test_returns_legal_actions_and_is_deterministic() {
  const RulesConfig cfg = default_config(3);
  for (int round : {0, 5, 12}) {
    const State s = random_position(cfg, round, 7 + round);
    MctsConfig mc;
    mc.iterations = 500;
    mc.seed = 99;
    Mcts a(mc), b(mc);
    const Action x = a.search(s, cfg);
    const Action y = b.search(s, cfg);
    CHECK(is_legal(s, cfg, x));
    CHECK_EQ(x, y);
    CHECK(a.stats().iterations == 500 || a.stats().children.size() == 1);
  }
}

void test_finds_winning_harvest() {
  // Last round, player 0 to move: harvesting the large tree in the center
  // (19 points in a 2-player game) wins; ending the turn loses 2 : 10.
  const RulesConfig cfg = default_config(2);
  State s = new_game(cfg);
  s.phase = Phase::kLifeCycle;
  s.round = static_cast<std::uint8_t>(cfg.num_rounds() - 1);
  s.sun = static_cast<std::uint8_t>(s.round % kNumSunPositions);
  s.players[0].light = 4;
  --s.players[0].on_player_board[kLarge];
  put_piece(s, kCenter, 0, kLarge);
  s.players[1].score = 10;

  MctsConfig mc;
  mc.iterations = 300;
  Mcts mcts(mc);
  CHECK_EQ(mcts.search(s, cfg), harvest_action(kCenter));
  CHECK(mcts.stats().children.front().value > 0.99);
}

void test_tree_reuse_within_a_turn() {
  const RulesConfig cfg = default_config(2);
  State s = random_position(cfg, 3, 11);
  s.players[s.current_player].light = 20;  // many options, several actions
  MctsConfig mc;
  mc.iterations = 2000;
  Mcts mcts(mc);
  const Action first = mcts.search(s, cfg);
  apply_action(s, cfg, first);
  if (s.phase != Phase::kGameOver) {
    mcts.search(s, cfg);
    CHECK(mcts.stats().reused_visits > 0);
  }

  // An unrelated position must not reuse anything.
  const State other = random_position(cfg, 8, 12);
  mcts.search(other, cfg);
  CHECK_EQ(mcts.stats().reused_visits, 0);
}

void test_full_games_between_mcts_players() {
  for (int n = 2; n <= 4; ++n) {
    const RulesConfig cfg = default_config(n);
    MctsConfig mc;
    mc.iterations = 100;
    std::vector<Mcts> bots;
    for (int p = 0; p < n; ++p) {
      mc.seed = 1 + p;
      bots.emplace_back(mc);
    }
    State s = new_game(cfg);
    while (s.phase != Phase::kGameOver) {
      const Action a = bots[s.current_player].search(s, cfg);
      CHECK(is_legal(s, cfg, a));
      apply_action(s, cfg, a);
    }
    CHECK_EQ(s.round, cfg.num_rounds());
  }
}

}  // namespace

int main() {
  test_rewards();
  test_returns_legal_actions_and_is_deterministic();
  test_finds_winning_harvest();
  test_tree_reuse_within_a_turn();
  test_full_games_between_mcts_players();
  return TEST_MAIN_RESULT();
}
