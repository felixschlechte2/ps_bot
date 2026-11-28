// Tests for position features, the linear evaluator, the greedy bot and the
// heuristic options of MCTS.
#include "check.hpp"
#include "ps/eval.hpp"
#include "ps/mcts.hpp"

using namespace ps;

namespace {

const int kCenter = cell_index(kBoard, 0, 0);

void place(State& s, int cell, int owner, int size) {
  PlayerState& p = s.players[owner];
  if (p.available[size] > 0) {
    --p.available[size];
  } else {
    --p.on_player_board[size];
  }
  put_piece(s, cell, owner, size);
}

State life_cycle_state(const RulesConfig& cfg) {
  State s = new_game(cfg);
  s.phase = Phase::kLifeCycle;
  return s;
}

void test_features() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  s.players[0].light = 7;
  s.players[0].score = 14;
  place(s, kCenter, 0, kLarge);
  const int edge = cell_index(kBoard, 3, -3);
  place(s, edge, 1, kSmall);
  AllFeatures f;
  compute_features(s, cfg, f);
  CHECK_EQ(f[0][kTokens], 14);
  CHECK_EQ(f[0][kLight], 7);
  CHECK_EQ(f[0][kLightEndPoints], 3);
  CHECK_EQ(f[0][kLargeOnBoard], 1);
  CHECK_EQ(f[0][kPiecesOnBoard], 1);
  CHECK_EQ(f[0][kBoardLeaves], 4);
  CHECK_EQ(f[0][kLargeLeaves], 4);
  CHECK_EQ(f[0][kHarvestValue], 19);  // 2 players: center takes the 3-leaf pile
  CHECK_EQ(f[0][kIncomeNext], 3);     // nothing shades the center tree
  CHECK_EQ(f[1][kSmallOnBoard], 1);
  CHECK_EQ(f[1][kBoardLeaves], 1);
  CHECK_EQ(f[0][kRoundsLeft], cfg.num_rounds());
  CHECK_EQ(f[0][kPlayerBoardPieces], 12);  // the large tree came from the board
  CHECK_EQ(f[0][kAvailableSmall], 4);
}

void test_shadow_features() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  const int next_sun = (s.sun + 1) % kNumSunPositions;
  place(s, kCenter, 1, kLarge);
  place(s, kBoard.shadow[next_sun][kCenter][0], 0, kMedium);
  AllFeatures f;
  compute_features(s, cfg, f);
  CHECK_EQ(f[0][kIncomeNext], 0);
  CHECK_EQ(f[0][kShadowedTreesNext], 1);
  CHECK_EQ(f[1][kShadowedTreesNext], 0);
}

void test_linear_eval_per_round() {
  LinearEval e;
  for (int k = 0; k < kMaxRounds; ++k) e.weights[k][kTokens] = k + 1;  // = rounds left
  FeatureVector f{};
  f[kTokens] = 10;
  CHECK(e.value(f, 1) == 10.0);
  CHECK(e.value(f, 3) == 30.0);
  CHECK(e.value(f, kMaxRounds) == 10.0 * kMaxRounds);
  CHECK(e.value(f, 0) == 10.0);  // clamped

  const RulesConfig cfg = default_config(2);
  State s = new_game(cfg);
  CHECK_EQ(rounds_left(s, cfg), 18);  // setup counts as the full game
  s.phase = Phase::kLifeCycle;
  s.round = 17;
  CHECK_EQ(rounds_left(s, cfg), 1);
}

void test_harvest_timing_features() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  // 2 rounds left, player 0 to move: 2 own turns, player 1 also 2.
  s.round = static_cast<std::uint8_t>(cfg.num_rounds() - 2);
  place(s, kCenter, 0, kLarge);                         // 1 turn needed
  place(s, cell_index(kBoard, 1, 0), 0, kMedium);       // 2 turns needed
  place(s, cell_index(kBoard, 2, 0), 0, kSmall);        // 3 turns: too late
  place(s, cell_index(kBoard, 3, 0), 0, kSeed);         // 4 turns: too late
  AllFeatures f;
  compute_features(s, cfg, f);
  CHECK_EQ(f[0][kTurnsLeft], 2);
  CHECK_EQ(f[0][kHarvestableTrees], 2);
  CHECK_EQ(f[0][kDeadPieces], 2);
  CHECK_EQ(f[0][kHarvestableLightNeeded], 4 + 7);
  // Center (4 leaves -> 3-leaf pile in 2-player games) 19, ring 1 (3 leaves) 18.
  CHECK_EQ(f[0][kHarvestableValue], 19 + 18);

  // Using the medium tree this turn costs it the current turn.
  s.locked |= CellMask{1} << cell_index(kBoard, 1, 0);
  compute_features(s, cfg, f);
  CHECK_EQ(f[0][kHarvestableTrees], 1);
  CHECK_EQ(f[0][kDeadPieces], 3);

  // After player 0 ended the turn, they have one turn less than player 1.
  s.locked = 0;
  s.current_player = 1;
  s.turns_done = 1;
  compute_features(s, cfg, f);
  CHECK_EQ(f[0][kTurnsLeft], 1);
  CHECK_EQ(f[1][kTurnsLeft], 2);
  CHECK_EQ(f[0][kHarvestableTrees], 1);
}

void test_greedy_takes_points() {
  // Scoring-only heuristic: harvesting the large tree is the best single step.
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  s.players[0].light = 4;
  place(s, kCenter, 0, kLarge);
  LinearEval score_only;
  score_only.set_constant(kTokens, 1.0);
  score_only.set_constant(kLightEndPoints, 1.0);
  std::uint64_t rng = 1;
  ActionList scratch;
  CHECK_EQ(greedy_action(s, cfg, score_only, rng, scratch), harvest_action(kCenter));
}

void test_mcts_with_evaluator() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  s.round = static_cast<std::uint8_t>(cfg.num_rounds() - 1);
  s.sun = static_cast<std::uint8_t>(s.round % kNumSunPositions);
  s.players[0].light = 4;
  place(s, kCenter, 0, kLarge);
  s.players[1].score = 10;

  LinearEval score_only;
  score_only.set_constant(kTokens, 1.0);
  for (int rounds : {-1, 0, 1}) {
    for (double greedy : {0.0, 0.5}) {
      MctsConfig mc;
      mc.iterations = 300;
      mc.use_evaluator = true;
      mc.evaluator = score_only;
      mc.rollout_rounds = rounds;
      mc.rollout_greedy_prob = greedy;
      Mcts mcts(mc);
      CHECK_EQ(mcts.search(s, cfg), harvest_action(kCenter));
    }
  }
}

void test_greedy_full_games() {
  for (int n = 2; n <= 4; ++n) {
    const RulesConfig cfg = default_config(n);
    LinearEval e;
    e.set_constant(kTokens, 1.0);
    for (int k = 6; k < kMaxRounds; ++k) {  // early game only
      e.weights[k][kIncomeNext3] = 1.0;
      e.weights[k][kAvailableSeeds] = 0.5;
    }
    std::uint64_t rng = 7;
    ActionList scratch, legal;
    State s = new_game(cfg);
    while (s.phase != Phase::kGameOver) {
      const Action a = greedy_action(s, cfg, e, rng, scratch);
      legal_actions(s, cfg, legal);
      bool ok = false;
      for (int i = 0; i < legal.size; ++i) ok |= legal.items[i] == a;
      CHECK(ok);
      apply_action(s, cfg, a);
    }
  }
}

}  // namespace

int main() {
  test_features();
  test_shadow_features();
  test_linear_eval_per_round();
  test_harvest_timing_features();
  test_greedy_takes_points();
  test_mcts_with_evaluator();
  test_greedy_full_games();
  return TEST_MAIN_RESULT();
}
