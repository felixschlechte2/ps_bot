#include "ps/features.hpp"

#include <algorithm>
#include <bit>

namespace ps {

int light_end_points(int light, const RulesConfig& cfg) {
  return light == 0 ? 0 : light / cfg.light_track_row_length + 1;
}

namespace {

// Light each player would earn with the sun at position `sun`.
void income_at(const State& s, int sun, std::array<int, kMaxPlayers>& income,
               std::array<int, kMaxPlayers>* shadowed) {
  std::array<std::uint8_t, kNumCells> shadow;
  compute_shadow_heights(s, sun, shadow);
  income.fill(0);
  for (CellMask m = s.occupied; m; m &= m - 1) {
    const int c = std::countr_zero(m);
    const int size = piece_size(s.cells[c]);
    if (size == kSeed) continue;
    const int owner = piece_owner(s.cells[c]);
    if (size > shadow[c]) {
      income[owner] += size;
    } else if (shadowed) {
      ++(*shadowed)[owner];
    }
  }
}

// Token points for harvesting trees on soils with the given leaf counts, taking
// tokens from a copy of the piles (richest soil first).
double token_value(const State& s, const RulesConfig& cfg,
                   const std::array<int, kNumLeafTypes + 1>& trees_by_leaves) {
  std::array<std::uint8_t, kNumLeafTypes> taken = s.pile_taken;
  double value = 0;
  for (int leaves = kNumLeafTypes; leaves >= 1; --leaves) {
    for (int t = 0; t < trees_by_leaves[leaves]; ++t) {
      int pile = leaves - 1;
      while (pile >= 0 && taken[pile] >= cfg.pile_size[pile]) --pile;
      value += pile >= 0 ? cfg.piles[pile][taken[pile]++] : cfg.empty_pile_bonus;
    }
  }
  return value;
}

// Own turns player p still gets, including the current round if p has not
// finished their turn in it yet.
int turns_left(const State& s, const RulesConfig& cfg, int p) {
  if (s.phase == Phase::kGameOver) return 0;
  if (s.phase == Phase::kSetup) return cfg.num_rounds();
  const int position = (p - s.first_player + s.num_players) % s.num_players;
  const bool finished = position < s.turns_done;
  return cfg.num_rounds() - s.round - (finished ? 1 : 0);
}

}  // namespace

void compute_features(const State& s, const RulesConfig& cfg, AllFeatures& out) {
  for (auto& f : out) f.fill(0.0);
  const int n = s.num_players;

  // Board counts.
  std::array<std::array<int, kNumLeafTypes + 1>, kMaxPlayers> large_by_leaves{};
  std::array<std::array<int, kNumLeafTypes + 1>, kMaxPlayers> harvestable_by_leaves{};
  std::array<int, kMaxPlayers> turns{};
  for (int p = 0; p < n; ++p) turns[p] = turns_left(s, cfg, p);
  // Light to take a piece of each size to a harvest: remaining grows + harvest.
  std::array<int, kNumSizes> light_to_harvest{};
  for (int size = 0; size < kNumSizes; ++size) {
    light_to_harvest[size] = cfg.harvest_cost;
    for (int k = size; k < kLarge; ++k) light_to_harvest[size] += cfg.grow_cost[k];
  }
  for (CellMask m = s.occupied; m; m &= m - 1) {
    const int c = std::countr_zero(m);
    const int p = piece_owner(s.cells[c]);
    const int size = piece_size(s.cells[c]);
    const int leaves = kBoard.leaves[c];
    FeatureVector& f = out[p];
    f[kSeedsOnBoard + size] += 1;
    f[kPiecesOnBoard] += 1;
    f[kBoardLeaves] += leaves;
    if (size == kLarge) {
      f[kLargeLeaves] += leaves;
      ++large_by_leaves[p][leaves];
    }
    // A piece already used this turn by the player to move loses this turn.
    const bool used = p == s.current_player && s.phase == Phase::kLifeCycle && (s.locked >> c & 1);
    if (kNumSizes - size <= turns[p] - (used ? 1 : 0)) {
      f[kHarvestableTrees] += 1;
      f[kHarvestableLightNeeded] += light_to_harvest[size];
      ++harvestable_by_leaves[p][leaves];
    } else {
      f[kDeadPieces] += 1;
    }
  }

  // Light income at the coming sun positions.
  std::array<int, kMaxPlayers> income;
  std::array<int, kMaxPlayers> shadowed{};
  const int next_sun = (s.sun + 1) % kNumSunPositions;
  income_at(s, next_sun, income, &shadowed);
  for (int p = 0; p < n; ++p) {
    out[p][kIncomeNext] = income[p];
    out[p][kIncomeNext3] = income[p];
    out[p][kShadowedTreesNext] = shadowed[p];
  }
  for (int k = 2; k <= 3; ++k) {
    income_at(s, (s.sun + k) % kNumSunPositions, income, nullptr);
    for (int p = 0; p < n; ++p) out[p][kIncomeNext3] += income[p];
  }

  const int rounds_left = std::max(0, cfg.num_rounds() - s.round);
  for (int p = 0; p < n; ++p) {
    const PlayerState& ps = s.players[p];
    FeatureVector& f = out[p];
    f[kIncomeNext3] /= 3.0;
    f[kTokens] = ps.score;
    f[kLight] = ps.light;
    f[kLightEndPoints] = light_end_points(ps.light, cfg);
    for (int k = 0; k < kNumSizes; ++k) {
      f[kAvailableSeeds + k] = ps.available[k];
      f[kPlayerBoardPieces] += ps.on_player_board[k];
    }
    f[kRoundsLeft] = rounds_left;
    f[kTurnsLeft] = turns[p];
    // Token values ignore what opponents take first.
    f[kHarvestValue] = token_value(s, cfg, large_by_leaves[p]);
    f[kHarvestableValue] = token_value(s, cfg, harvestable_by_leaves[p]);
  }
}

}  // namespace ps
