// Neural network input encoding (AlphaZero). See docs/ALPHAZERO.md.
//
// Positions are encoded from the point of view of the player to move:
// relative seat 0 is that player, seats 1..3 follow in turn order; seats of
// absent players are masked. The board is rotated so that the sun is always at
// position 0 ("canonical frame"); policies are expressed in that frame too.
#pragma once

#include <array>
#include <cstdint>

#include "ps/actions.hpp"
#include "ps/features.hpp"

namespace ps {

inline constexpr int kCellFeatures = 33;
inline constexpr int kPlayerFeatures = 45;
inline constexpr int kGlobalFeatures = 19;

// Rotation that maps the current sun position to position 0.
int canonical_rotation(const State& s);

// cell index after rotating the board by `rot` steps (rot = 0..5).
int rotate_cell(int cell, int rot);

// Action in the canonical frame and back.
Action to_canonical(Action a, int rot);
Action from_canonical(Action a, int rot);

// Actual player sitting in relative seat k (k < num_players).
inline int seat_player(const State& s, int k) { return (s.current_player + k) % s.num_players; }

struct EncodedState {
  std::array<float, kNumCells * kCellFeatures> cells{};     // canonical cell order
  std::array<float, kMaxPlayers * kPlayerFeatures> players{};  // relative seats
  std::array<float, kGlobalFeatures> global{};
  std::array<float, kMaxPlayers> player_mask{};              // 1 = seat present
};

// Writes the encoding of `s` into the given buffers (sizes as in EncodedState).
void encode_state(const State& s, const RulesConfig& cfg, float* cells, float* players,
                  float* global, float* player_mask);

}  // namespace ps
