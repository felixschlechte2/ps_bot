// Action encoding, legal move generation and state transitions.
// See docs/RULES.md §4–§8; mirrors reference/ps_reference.py.
#pragma once

#include <array>
#include <cstdint>

#include "ps/config.hpp"
#include "ps/state.hpp"

namespace ps {

// Flat action ids (also the policy index for learning):
//   0                 end turn
//   1 .. 4            buy size
//   5 .. 41           setup: place small tree on cell
//   42 .. 78          grow cell
//   79 .. 115         harvest cell
//   116 .. 1484       plant src * 37 + dst
using Action = std::uint16_t;

inline constexpr Action kEndTurn = 0;
inline constexpr Action kBuyBase = 1;
inline constexpr Action kSetupBase = kBuyBase + kNumSizes;
inline constexpr Action kGrowBase = kSetupBase + kNumCells;
inline constexpr Action kHarvestBase = kGrowBase + kNumCells;
inline constexpr Action kPlantBase = kHarvestBase + kNumCells;
inline constexpr int kNumActions = kPlantBase + kNumCells * kNumCells;

constexpr Action buy_action(int size) { return static_cast<Action>(kBuyBase + size); }
constexpr Action setup_action(int cell) { return static_cast<Action>(kSetupBase + cell); }
constexpr Action grow_action(int cell) { return static_cast<Action>(kGrowBase + cell); }
constexpr Action harvest_action(int cell) { return static_cast<Action>(kHarvestBase + cell); }
constexpr Action plant_action(int src, int dst) {
  return static_cast<Action>(kPlantBase + src * kNumCells + dst);
}

struct ActionList {
  std::array<Action, kNumActions> items;
  int size = 0;
  void push(Action a) { items[size++] = a; }
};

int buy_price(const State& s, const RulesConfig& cfg, int player, int size);

void legal_actions(const State& s, const RulesConfig& cfg, ActionList& out);

// Applies a legal action (not validated in release builds).
void apply_action(State& s, const RulesConfig& cfg, Action a);

// Final score: tokens + 1 point per started row of the light track.
int final_score(const State& s, const RulesConfig& cfg, int player);

// Number of seeds and trees the player has on the main board.
int pieces_on_board(const State& s, int player);

// Bit p is set iff player p wins (ties on score and pieces share the win).
int winners_mask(const State& s, const RulesConfig& cfg);

// Checks internal consistency of a state (piece conservation, masks, ranges).
// Returns nullptr if consistent, otherwise a description of the first problem.
// Meant for tests and debug builds; apply_action calls it when NDEBUG is unset.
const char* check_invariants(const State& s, const RulesConfig& cfg);

}  // namespace ps
