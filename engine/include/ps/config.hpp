// Rule parameters of Photosynthesis. See docs/RULES.md for the specification.
// Values marked [ASSUMPTION] are not confirmed by the rulebook or the components yet.
#pragma once

#include <array>
#include <cstdint>

namespace ps {

inline constexpr int kMinPlayers = 2;
inline constexpr int kMaxPlayers = 4;
inline constexpr int kNumSizes = 4;  // seed, small, medium, large
inline constexpr int kNumSunPositions = 6;
inline constexpr int kNumLeafTypes = 4;  // 1..4 leaves
inline constexpr int kMaxColumnCapacity = 4;
inline constexpr int kMaxPileSize = 9;

enum Size : std::uint8_t { kSeed = 0, kSmall = 1, kMedium = 2, kLarge = 3 };

struct RulesConfig {
  int num_players = 2;
  int revolutions = 3;               // 4 in the advanced variant
  bool shadow_restriction = false;   // advanced variant: no plant/grow in shadow
  int light_cap = 20;
  int harvest_cost = 4;
  int plant_cost = 1;
  std::array<int, kNumSizes - 1> grow_cost = {1, 2, 3};  // to small, medium, large

  // Player board column per size; prices from cheapest (bottom) to most
  // expensive (top). Confirmed from the player board.
  std::array<int, kNumSizes> column_capacity = {4, 4, 3, 2};
  std::array<std::array<int, kMaxColumnCapacity>, kNumSizes> prices = {{
      {1, 1, 2, 2},
      {2, 2, 3, 3},
      {3, 3, 4, 0},
      {4, 5, 0, 0},
  }};

  // Pieces in the available area at the start (includes the 2 small trees that
  // are placed during setup).
  std::array<int, kNumSizes> initial_available = {2, 4, 1, 0};
  int setup_trees_per_player = 2;

  // Scoring token piles indexed by leaves - 1, listed top to bottom. [ASSUMPTION]
  std::array<int, kNumLeafTypes> pile_size = {9, 7, 5, 3};
  std::array<std::array<int, kMaxPileSize>, kNumLeafTypes> piles = {{
      {14, 14, 13, 13, 13, 12, 12, 12, 12},
      {17, 16, 16, 14, 14, 13, 13, 0, 0},
      {19, 18, 18, 17, 17, 0, 0, 0, 0},
      {22, 21, 20, 0, 0, 0, 0, 0, 0},
  }};

  // End scoring of leftover light: 1 point per started row of the light
  // track. Rows are {0,1,2}, {3,4,5}, ..., {18,19,20}; 0 light scores nothing.
  int light_track_row_length = 3;

  // Points for harvesting when the matching pile and all lower piles are empty
  // (not covered by the rules; project decision).
  int empty_pile_bonus = 1;

  int num_rounds() const { return revolutions * kNumSunPositions; }
};

// Standard rules for the given player count (2 players: 4-leaf pile unused).
inline RulesConfig default_config(int num_players) {
  RulesConfig cfg;
  cfg.num_players = num_players;
  if (num_players == 2) cfg.pile_size[3] = 0;
  return cfg;
}

}  // namespace ps
