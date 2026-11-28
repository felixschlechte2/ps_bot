// Position features for heuristics: measurable properties of a position from
// the point of view of one player. Heuristics combine them (see eval.hpp and
// the Python package `heuristics`).
#pragma once

#include <array>

#include "ps/config.hpp"
#include "ps/state.hpp"

namespace ps {

enum Feature : int {
  kTokens,              // points from collected scoring tokens
  kLight,               // current light points
  kLightEndPoints,      // points the light would give at game end (started rows)
  kIncomeNext,          // light earned at the next sun position (current board)
  kIncomeNext3,         // average light over the next 3 sun positions
  kSeedsOnBoard,
  kSmallOnBoard,
  kMediumOnBoard,
  kLargeOnBoard,
  kPiecesOnBoard,       // all own seeds and trees on the board (tie-break)
  kBoardLeaves,         // sum of soil leaves under all own pieces
  kLargeLeaves,         // sum of soil leaves under own large trees
  kHarvestValue,        // token points if all own large trees were harvested now
  kAvailableSeeds,
  kAvailableSmall,
  kAvailableMedium,
  kAvailableLarge,
  kPlayerBoardPieces,   // pieces still to buy on the player board
  kShadowedTreesNext,   // own trees without light at the next sun position
  kRoundsLeft,          // same for every player; for phase-dependent formulas
  // Harvest timing. A piece needs one own turn per remaining step (a space can
  // be used once per turn): seed 4 turns, small 3, medium 2, large 1.
  kTurnsLeft,           // own turns still to come, including the current one
  kHarvestableTrees,    // own pieces that can still be harvested in time
  kHarvestableLightNeeded,  // light to grow and harvest all of those
  kHarvestableValue,    // token points they would bring (tokens left, richest soil first)
  kDeadPieces,          // own pieces that can no longer be harvested
  kNumFeatures
};

inline constexpr std::array<const char*, kNumFeatures> kFeatureNames = {
    "tokens",         "light",           "light_end_points",  "income_next",
    "income_next3",   "seeds_on_board",  "small_on_board",    "medium_on_board",
    "large_on_board", "pieces_on_board", "board_leaves",      "large_leaves",
    "harvest_value",  "available_seeds", "available_small",   "available_medium",
    "available_large", "player_board_pieces", "shadowed_trees_next", "rounds_left",
    "turns_left",     "harvestable_trees", "harvestable_light_needed", "harvestable_value",
    "dead_pieces",
};

using FeatureVector = std::array<double, kNumFeatures>;
using AllFeatures = std::array<FeatureVector, kMaxPlayers>;

// Features of every player in the position (entries beyond num_players are 0).
void compute_features(const State& s, const RulesConfig& cfg, AllFeatures& out);

// End-of-game points for leftover light (1 per started row of the track).
int light_end_points(int light, const RulesConfig& cfg);

}  // namespace ps
