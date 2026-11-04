// Unit tests for single rules (docs/RULES.md §4–§8).
#include <algorithm>

#include "check.hpp"
#include "ps/actions.hpp"

using namespace ps;

namespace {

const int kCenter = cell_index(kBoard, 0, 0);

bool has(const ActionList& list, Action a) {
  return std::find(list.items.begin(), list.items.begin() + list.size, a) !=
         list.items.begin() + list.size;
}

ActionList legal(const State& s, const RulesConfig& cfg) {
  ActionList list;
  legal_actions(s, cfg, list);
  return list;
}

// Puts a piece of `owner` on the board, taking it from the available area or
// the player board so that piece counts stay consistent.
void place(State& s, int cell, int owner, int size) {
  PlayerState& p = s.players[owner];
  if (p.available[size] > 0) {
    --p.available[size];
  } else {
    --p.on_player_board[size];
  }
  put_piece(s, cell, owner, size);
}

// A state in the life cycle phase with plenty of light for player 0.
State life_cycle_state(const RulesConfig& cfg) {
  State s = new_game(cfg);
  s.phase = Phase::kLifeCycle;
  s.players[0].light = 20;
  return s;
}

void test_setup() {
  const RulesConfig cfg = default_config(2);
  State s = new_game(cfg);
  CHECK_EQ(legal(s, cfg).size, 18);  // empty edge spaces only
  for (int i = 0; i < 4; ++i) {
    CHECK_EQ(s.current_player, i % 2);
    apply_action(s, cfg, legal(s, cfg).items[0]);
  }
  CHECK(s.phase == Phase::kLifeCycle);
  CHECK_EQ(s.current_player, 0);
  CHECK_EQ(s.sun, 0);
  CHECK_EQ(s.players[0].available[kSmall], 2);
  // Photosynthesis already happened without moving the sun.
  CHECK(s.players[0].light + s.players[1].light > 0);
}

void test_buy_prices() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  const int expected[] = {1, 1, 2, 2};
  for (int price : expected) {
    CHECK_EQ(buy_price(s, cfg, 0, kSeed), price);
    const int before = s.players[0].light;
    apply_action(s, cfg, buy_action(kSeed));
    CHECK_EQ(s.players[0].light, before - price);
  }
  CHECK_EQ(s.players[0].on_player_board[kSeed], 0);
  CHECK_EQ(s.players[0].available[kSeed], 6);
  CHECK(!has(legal(s, cfg), buy_action(kSeed)));

  s.players[0].light = 4;  // large tree costs 4, then 5
  CHECK(has(legal(s, cfg), buy_action(kLarge)));
  apply_action(s, cfg, buy_action(kLarge));
  CHECK(!has(legal(s, cfg), buy_action(kLarge)));
}

void test_plant_range_and_locks() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  place(s, kCenter, 0, kMedium);
  ActionList list = legal(s, cfg);
  int plants = 0;
  for (int i = 0; i < list.size; ++i) plants += list.items[i] >= kPlantBase;
  CHECK_EQ(plants, 18);  // all spaces within distance 2

  const int dst = kBoard.shadow[0][kCenter][1];  // distance 2
  apply_action(s, cfg, plant_action(kCenter, dst));
  list = legal(s, cfg);
  CHECK(!has(list, grow_action(kCenter)));  // source tree is locked
  CHECK(!has(list, grow_action(dst)));      // new seed is locked
  for (int i = 0; i < list.size; ++i)
    CHECK(list.items[i] < kPlantBase);  // only one seed per tree per turn

  apply_action(s, cfg, kEndTurn);  // player 1
  apply_action(s, cfg, kEndTurn);  // next round, player 1 starts
  CHECK_EQ(s.current_player, 1);
  CHECK_EQ(s.locked, CellMask{0});
}

void test_plant_needs_empty_target() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  place(s, kCenter, 0, kSmall);
  const int next = kBoard.shadow[0][kCenter][0];
  place(s, next, 1, kSeed);
  CHECK(!has(legal(s, cfg), plant_action(kCenter, next)));
}

void test_grow_returns_piece_or_discards() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  place(s, kCenter, 0, kSeed);
  apply_action(s, cfg, grow_action(kCenter));
  CHECK_EQ(piece_size(s.cells[kCenter]), kSmall);
  CHECK_EQ(s.players[0].light, 19);
  // Seed column was full (4 of 4): the seed goes to the box.
  CHECK_EQ(s.players[0].on_player_board[kSeed], 4);
  CHECK_EQ(s.players[0].available[kSmall], 3);

  apply_action(s, cfg, kEndTurn);
  apply_action(s, cfg, kEndTurn);
  apply_action(s, cfg, kEndTurn);  // player 1 starts this round
  s.players[0].on_player_board[kSmall] = 3;
  apply_action(s, cfg, grow_action(kCenter));
  CHECK_EQ(s.players[0].on_player_board[kSmall], 4);  // returned to the board
}

void test_grow_needs_available_piece() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  place(s, kCenter, 0, kMedium);
  CHECK(!has(legal(s, cfg), grow_action(kCenter)));  // no large tree available
  s.players[0].available[kLarge] = 1;
  CHECK(has(legal(s, cfg), grow_action(kCenter)));
  s.players[0].light = 2;
  CHECK(!has(legal(s, cfg), grow_action(kCenter)));  // costs 3
}

void test_harvest_tokens() {
  RulesConfig cfg = default_config(3);
  State s = life_cycle_state(cfg);
  const int edge = cell_index(kBoard, 3, -3);
  place(s, edge, 0, kLarge);
  apply_action(s, cfg, harvest_action(edge));
  CHECK_EQ(s.players[0].score, 14);
  CHECK_EQ(s.players[0].light, 16);
  CHECK_EQ(s.players[0].on_player_board[kLarge], 2);  // returned
  CHECK(s.cells[edge] == kEmptyCell);
  // The harvested space stays locked for the rest of the turn.
  place(s, kCenter, 0, kLarge);
  CHECK(!has(legal(s, cfg), plant_action(kCenter, edge)));

  // Empty piles fall through to fewer leaves, then give nothing.
  State t = life_cycle_state(cfg);
  t.pile_taken = {static_cast<std::uint8_t>(cfg.pile_size[0]), 0,
                  static_cast<std::uint8_t>(cfg.pile_size[2]),
                  static_cast<std::uint8_t>(cfg.pile_size[3])};
  place(t, kCenter, 0, kLarge);
  apply_action(t, cfg, harvest_action(kCenter));
  CHECK_EQ(t.players[0].score, 17);  // top of the 2-leaf pile
  t.pile_taken[1] = static_cast<std::uint8_t>(cfg.pile_size[1]);
  const int ring1 = kBoard.shadow[0][kCenter][0];
  place(t, ring1, 0, kLarge);
  apply_action(t, cfg, harvest_action(ring1));
  CHECK_EQ(t.players[0].score, 17 + cfg.empty_pile_bonus);  // all lower piles empty
}

void test_two_player_center_uses_three_leaf_pile() {
  const RulesConfig cfg = default_config(2);
  State s = life_cycle_state(cfg);
  place(s, kCenter, 0, kLarge);
  apply_action(s, cfg, harvest_action(kCenter));
  CHECK_EQ(s.players[0].score, 19);
}

void test_shadow_restriction() {
  RulesConfig cfg = default_config(2);
  cfg.shadow_restriction = true;
  State s = life_cycle_state(cfg);
  s.players[0].available = {1, 1, 1, 1};
  // Sun 0: a large tree on the center shades the next 3 spaces.
  place(s, kCenter, 1, kLarge);
  const int a = kBoard.shadow[0][kCenter][0];
  const int b = kBoard.shadow[0][kCenter][1];
  place(s, a, 0, kMedium);  // shadow 3 >= 2: cannot grow
  place(s, b, 0, kSmall);   // can plant, but not into the shadow
  const ActionList list = legal(s, cfg);
  CHECK(!has(list, grow_action(a)));
  CHECK(!has(list, grow_action(b)));
  CHECK(!has(list, plant_action(b, kBoard.shadow[0][kCenter][2])));
  CHECK(has(list, plant_action(b, kBoard.shadow[1][b][0])));  // off the shadow line

  cfg.shadow_restriction = false;
  CHECK(has(legal(s, cfg), grow_action(a)));
}

void test_round_flow_and_game_end() {
  const RulesConfig cfg = default_config(3);
  State s = new_game(cfg);
  while (s.phase == Phase::kSetup) apply_action(s, cfg, legal(s, cfg).items[0]);
  for (int round = 0; round < cfg.num_rounds(); ++round) {
    CHECK_EQ(s.round, round);
    CHECK_EQ(s.sun, round % kNumSunPositions);
    CHECK_EQ(s.first_player, round % 3);
    for (int t = 0; t < 3; ++t) {
      CHECK_EQ(s.current_player, (round + t) % 3);
      apply_action(s, cfg, kEndTurn);
    }
  }
  CHECK(s.phase == Phase::kGameOver);
  CHECK_EQ(legal(s, cfg).size, 0);
}

void test_light_end_scoring() {
  const RulesConfig cfg = default_config(2);
  State s = new_game(cfg);
  const int light[] = {0, 1, 2, 3, 5, 6, 17, 18, 20};
  const int points[] = {0, 1, 1, 2, 2, 3, 6, 7, 7};
  for (int i = 0; i < 9; ++i) {
    s.players[0].light = static_cast<std::uint8_t>(light[i]);
    CHECK_EQ(final_score(s, cfg, 0), points[i]);
  }
}

void test_winners_and_tie_break() {
  const RulesConfig cfg = default_config(3);
  State s = new_game(cfg);
  s.phase = Phase::kGameOver;
  s.players[0].score = 30;
  s.players[1].score = 28;
  s.players[1].light = 5;  // 28 + 2 (second row of the light track) = 30
  s.players[2].score = 10;
  CHECK_EQ(final_score(s, cfg, 1), 30);
  CHECK_EQ(winners_mask(s, cfg), 0b011);  // tie, same pieces: shared win
  place(s, kCenter, 1, kSeed);
  CHECK_EQ(winners_mask(s, cfg), 0b010);  // more pieces on the board
}

}  // namespace

int main() {
  test_setup();
  test_buy_prices();
  test_plant_range_and_locks();
  test_plant_needs_empty_target();
  test_grow_returns_piece_or_discards();
  test_grow_needs_available_piece();
  test_harvest_tokens();
  test_two_player_center_uses_three_leaf_pile();
  test_shadow_restriction();
  test_round_flow_and_game_end();
  test_light_end_scoring();
  test_winners_and_tie_break();
  return TEST_MAIN_RESULT();
}
