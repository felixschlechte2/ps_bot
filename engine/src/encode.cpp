#include "ps/encode.hpp"

#include <algorithm>

namespace ps {

namespace {

// rot[k][c]: cell c after rotating the board k times by 60 degrees with
// (q, r) -> (-r, q + r). That rotation maps kDirs[i] to kDirs[i - 1], so
// rotating `sun` times moves the sun from position `sun` to position 0.
struct RotationTables {
  std::array<std::array<std::int8_t, kNumCells>, kNumSunPositions> rot{};
  std::array<std::array<std::int8_t, kNumCells>, kNumSunPositions> inv{};
};

constexpr RotationTables make_rotation_tables() {
  RotationTables t;
  for (int c = 0; c < kNumCells; ++c) {
    int q = kBoard.coord[c].q, r = kBoard.coord[c].r;
    for (int k = 0; k < kNumSunPositions; ++k) {
      const int rotated = cell_index(kBoard, q, r);
      t.rot[k][c] = static_cast<std::int8_t>(rotated);
      t.inv[k][rotated] = static_cast<std::int8_t>(c);
      const int nq = -r, nr = q + r;
      q = nq;
      r = nr;
    }
  }
  return t;
}

constexpr RotationTables kRotation = make_rotation_tables();

// Scales that bring the engineered features (features.hpp) to roughly [0, 1].
constexpr std::array<float, kNumFeatures> kFeatureScale = {
    100, 20, 7, 20, 20,   // tokens, light, light_end_points, income_next, income_next3
    6, 8, 4, 2, 20,       // seeds/small/medium/large on board, pieces_on_board
    40, 8, 40,            // board_leaves, large_leaves, harvest_value
    6, 8, 4, 2, 13, 14,   // available x4, player_board_pieces, shadowed_trees_next
    24, 24, 14, 100, 150, 14,  // rounds_left, turns_left, harvestable x3, dead_pieces
};

constexpr std::array<float, kNumSizes> kPieceTotal = {6, 8, 4, 2};

Action map_action(Action a, const std::array<std::int8_t, kNumCells>& table) {
  if (a < kSetupBase) return a;  // end turn, buy
  if (a < kGrowBase) return setup_action(table[a - kSetupBase]);
  if (a < kHarvestBase) return grow_action(table[a - kGrowBase]);
  if (a < kPlantBase) return harvest_action(table[a - kHarvestBase]);
  const int src = (a - kPlantBase) / kNumCells, dst = (a - kPlantBase) % kNumCells;
  return plant_action(table[src], table[dst]);
}

}  // namespace

int canonical_rotation(const State& s) { return s.sun; }

int rotate_cell(int cell, int rot) { return kRotation.rot[rot][cell]; }

Action to_canonical(Action a, int rot) { return map_action(a, kRotation.rot[rot]); }

Action from_canonical(Action a, int rot) { return map_action(a, kRotation.inv[rot]); }

void encode_state(const State& s, const RulesConfig& cfg, float* cells, float* players,
                  float* global, float* player_mask) {
  std::fill(cells, cells + kNumCells * kCellFeatures, 0.0f);
  std::fill(players, players + kMaxPlayers * kPlayerFeatures, 0.0f);
  std::fill(global, global + kGlobalFeatures, 0.0f);
  std::fill(player_mask, player_mask + kMaxPlayers, 0.0f);
  const int n = s.num_players;
  const int rot = canonical_rotation(s);
  // relative seat of each actual player
  std::array<int, kMaxPlayers> seat_of{};
  for (int k = 0; k < n; ++k) seat_of[seat_player(s, k)] = k;

  // Shadow heights for all sun positions, indexed relative to the current one.
  std::array<std::array<std::uint8_t, kNumCells>, kNumSunPositions> shadow;
  for (int j = 0; j < kNumSunPositions; ++j)
    compute_shadow_heights(s, (s.sun + j) % kNumSunPositions, shadow[j]);

  // --- cells (canonical order) ---
  for (int c = 0; c < kNumCells; ++c) {
    float* f = cells + rotate_cell(c, rot) * kCellFeatures;
    const std::uint8_t piece = s.cells[c];
    if (piece == kEmptyCell) {
      f[0] = 1;
    } else {
      const int seat = seat_of[piece_owner(piece)];
      const int size = piece_size(piece);
      f[1 + seat * kNumSizes + size] = 1;
      f[31] = size / 3.0f;
      f[32] = seat == 0 ? 1.0f : 0.0f;
    }
    f[17 + kBoard.leaves[c] - 1] = 1;                       // 17..20
    f[21] = (s.locked >> c & 1) ? 1.0f : 0.0f;
    for (int j = 0; j < kNumSunPositions; ++j) f[22 + j] = shadow[j][c] / 3.0f;  // 22..27
    const int rc = rotate_cell(c, rot);
    f[28] = kBoard.coord[rc].q / 3.0f;
    f[29] = kBoard.coord[rc].r / 3.0f;
    f[30] = -(kBoard.coord[rc].q + kBoard.coord[rc].r) / 3.0f;
  }

  // --- players (relative seats) ---
  AllFeatures feats;
  compute_features(s, cfg, feats);
  for (int k = 0; k < n; ++k) {
    const int p = seat_player(s, k);
    const PlayerState& ps = s.players[p];
    float* f = players + k * kPlayerFeatures;
    player_mask[k] = 1;
    f[0] = 1;
    f[1] = ps.light / 20.0f;
    f[2] = light_end_points(ps.light, cfg) / 7.0f;
    f[3] = ps.score / 100.0f;
    for (int size = 0; size < kNumSizes; ++size) {
      f[4 + size] = ps.available[size] / kPieceTotal[size];
      f[8 + size] = static_cast<float>(ps.on_player_board[size]) / cfg.column_capacity[size];
      f[12 + size] = ps.on_player_board[size] ? buy_price(s, cfg, p, size) / 5.0f : 0.0f;
    }
    const int position = (p - s.first_player + n) % n;
    f[16] = (s.phase == Phase::kLifeCycle && position < s.turns_done) ? 1.0f : 0.0f;
    f[17] = p == s.first_player ? 1.0f : 0.0f;
    f[18] = position / 3.0f;
    for (int i = 0; i < kNumFeatures; ++i) f[19 + i] = static_cast<float>(feats[p][i]) / kFeatureScale[i];
    f[19 + kNumFeatures] = final_score(s, cfg, p) / 100.0f;
  }

  // --- global ---
  global[0] = s.phase == Phase::kSetup ? 1.0f : 0.0f;
  global[1] = s.phase == Phase::kLifeCycle ? 1.0f : 0.0f;
  global[2] = s.round / 24.0f;
  global[3] = std::max(0, cfg.num_rounds() - s.round) / 24.0f;
  global[4] = cfg.num_rounds() / 24.0f;
  global[5 + n - kMinPlayers] = 1;  // 5..7
  global[8] = cfg.shadow_restriction ? 1.0f : 0.0f;
  global[9] = s.turns_done / 4.0f;
  for (int i = 0; i < kNumLeafTypes; ++i) {
    const int left = cfg.pile_size[i] - s.pile_taken[i];
    global[10 + i] = left / static_cast<float>(kMaxPileSize);
    global[14 + i] = left > 0 ? cfg.piles[i][s.pile_taken[i]] / 22.0f : 0.0f;
  }
  global[18] = (s.round % kNumSunPositions) / 5.0f;
}

}  // namespace ps
