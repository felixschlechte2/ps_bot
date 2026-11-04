// Game state. A plain, fixed-size struct so it can be copied with memcpy
// (copy-make search, no undo). See docs/RULES.md.
#pragma once

#include <array>
#include <cstdint>

#include "ps/board.hpp"
#include "ps/config.hpp"

namespace ps {

inline constexpr std::uint8_t kEmptyCell = 0xFF;

// Cell encoding: kEmptyCell, or owner * kNumSizes + size.
constexpr std::uint8_t encode_piece(int owner, int size) {
  return static_cast<std::uint8_t>(owner * kNumSizes + size);
}
constexpr int piece_owner(std::uint8_t cell) { return cell / kNumSizes; }
constexpr int piece_size(std::uint8_t cell) { return cell % kNumSizes; }

enum class Phase : std::uint8_t { kSetup, kLifeCycle, kGameOver };

struct PlayerState {
  std::uint8_t light = 0;
  std::array<std::uint8_t, kNumSizes> on_player_board{};  // per column count
  std::array<std::uint8_t, kNumSizes> available{};
  std::uint16_t score = 0;  // sum of collected scoring tokens

  bool operator==(const PlayerState&) const = default;
};

struct State {
  std::array<std::uint8_t, kNumCells> cells{};
  CellMask occupied = 0;
  CellMask locked = 0;  // spaces used by the current player this turn
  std::array<PlayerState, kMaxPlayers> players{};
  std::array<std::uint8_t, kNumLeafTypes> pile_taken{};  // tokens taken per pile
  std::uint8_t num_players = 0;
  std::uint8_t round = 0;  // 0-based
  std::uint8_t sun = 0;    // sun position 0..5
  std::uint8_t first_player = 0;
  std::uint8_t current_player = 0;
  std::uint8_t turns_done = 0;  // turns finished in the current round / setup
  Phase phase = Phase::kSetup;

  bool operator==(const State&) const = default;
};

State new_game(const RulesConfig& cfg);

// Places a piece on an empty cell (no rule checks, no cost). Used by setup,
// actions and tests.
void put_piece(State& s, int cell, int owner, int size);
void remove_piece(State& s, int cell);

// shadow[c] = height of the tallest tree shading cell c at sun position `sun`.
void compute_shadow_heights(const State& s, int sun,
                            std::array<std::uint8_t, kNumCells>& shadow);

// Adds light points for the current sun position (capped).
void photosynthesis(State& s, const RulesConfig& cfg);

}  // namespace ps
