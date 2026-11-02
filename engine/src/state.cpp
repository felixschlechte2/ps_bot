#include "ps/state.hpp"

#include <algorithm>

namespace ps {

State new_game(const RulesConfig& cfg) {
  State s;
  s.cells.fill(kEmptyCell);
  s.num_players = static_cast<std::uint8_t>(cfg.num_players);
  for (int p = 0; p < cfg.num_players; ++p) {
    for (int k = 0; k < kNumSizes; ++k) {
      s.players[p].on_player_board[k] = static_cast<std::uint8_t>(cfg.column_capacity[k]);
      s.players[p].available[k] = static_cast<std::uint8_t>(cfg.initial_available[k]);
    }
  }
  return s;
}

void put_piece(State& s, int cell, int owner, int size) {
  s.cells[cell] = encode_piece(owner, size);
  s.occupied |= CellMask{1} << cell;
}

void remove_piece(State& s, int cell) {
  s.cells[cell] = kEmptyCell;
  s.occupied &= ~(CellMask{1} << cell);
}

void compute_shadow_heights(const State& s, int sun,
                            std::array<std::uint8_t, kNumCells>& shadow) {
  shadow.fill(0);
  for (int c = 0; c < kNumCells; ++c) {
    if (s.cells[c] == kEmptyCell) continue;
    const int h = piece_size(s.cells[c]);
    for (int k = 0; k < h; ++k) {
      const int t = kBoard.shadow[sun][c][k];
      if (t == kNoCell) break;
      shadow[t] = std::max<std::uint8_t>(shadow[t], static_cast<std::uint8_t>(h));
    }
  }
}

void photosynthesis(State& s, const RulesConfig& cfg) {
  std::array<std::uint8_t, kNumCells> shadow;
  compute_shadow_heights(s, s.sun, shadow);
  std::array<int, kMaxPlayers> gain{};
  for (int c = 0; c < kNumCells; ++c) {
    if (s.cells[c] == kEmptyCell) continue;
    const int h = piece_size(s.cells[c]);
    if (h > shadow[c]) gain[piece_owner(s.cells[c])] += h;
  }
  for (int p = 0; p < s.num_players; ++p) {
    const int light = std::min(cfg.light_cap, s.players[p].light + gain[p]);
    s.players[p].light = static_cast<std::uint8_t>(light);
  }
}

}  // namespace ps
