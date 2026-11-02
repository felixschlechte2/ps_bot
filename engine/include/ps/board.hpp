// Fixed board geometry, precomputed at compile time. See docs/RULES.md §1 and §5.
#pragma once

#include <array>
#include <cstdint>

#include "ps/config.hpp"

namespace ps {

inline constexpr int kNumCells = 37;
inline constexpr int kBoardRadius = 3;
inline constexpr int kMaxShadowLength = 3;
inline constexpr std::int8_t kNoCell = -1;

using CellMask = std::uint64_t;

struct Axial {
  int q;
  int r;
};

// Axial direction vectors; consecutive entries are adjacent directions.
inline constexpr std::array<Axial, kNumSunPositions> kDirs = {{
    {1, 0}, {1, -1}, {0, -1}, {-1, 0}, {-1, 1}, {0, 1},
}};

constexpr int abs_int(int x) { return x < 0 ? -x : x; }
constexpr int max3(int a, int b, int c) {
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}
constexpr int hex_length(int q, int r) {
  return max3(abs_int(q), abs_int(r), abs_int(q + r));
}

struct BoardTables {
  std::array<Axial, kNumCells> coord{};
  std::array<std::uint8_t, kNumCells> ring{};    // distance from the center
  std::array<std::uint8_t, kNumCells> leaves{};  // 4 - ring
  std::array<std::array<std::uint8_t, kNumCells>, kNumCells> dist{};
  // shadow[p][c][k]: k-th space (0-based) shaded by a tree on c when the sun
  // is at position p, or kNoCell beyond the board edge.
  std::array<std::array<std::array<std::int8_t, kMaxShadowLength>, kNumCells>,
             kNumSunPositions>
      shadow{};
  // seed_range[h][c]: spaces at distance 1..h from c (h = tree size 0..3).
  std::array<std::array<CellMask, kNumCells>, kNumSizes> seed_range{};
  CellMask edge_mask = 0;
  CellMask all_mask = 0;
};

constexpr int cell_index(const BoardTables& t, int q, int r) {
  for (int c = 0; c < kNumCells; ++c)
    if (t.coord[c].q == q && t.coord[c].r == r) return c;
  return kNoCell;
}

constexpr BoardTables make_board_tables() {
  BoardTables t;
  int n = 0;
  for (int r = -kBoardRadius; r <= kBoardRadius; ++r)
    for (int q = -kBoardRadius; q <= kBoardRadius; ++q)
      if (hex_length(q, r) <= kBoardRadius) t.coord[n++] = {q, r};

  for (int c = 0; c < kNumCells; ++c) {
    t.ring[c] = static_cast<std::uint8_t>(hex_length(t.coord[c].q, t.coord[c].r));
    t.leaves[c] = static_cast<std::uint8_t>(kNumLeafTypes - t.ring[c]);
    t.all_mask |= CellMask{1} << c;
    if (t.ring[c] == kBoardRadius) t.edge_mask |= CellMask{1} << c;
  }

  for (int a = 0; a < kNumCells; ++a)
    for (int b = 0; b < kNumCells; ++b)
      t.dist[a][b] = static_cast<std::uint8_t>(hex_length(
          t.coord[a].q - t.coord[b].q, t.coord[a].r - t.coord[b].r));

  for (int p = 0; p < kNumSunPositions; ++p)
    for (int c = 0; c < kNumCells; ++c)
      for (int k = 0; k < kMaxShadowLength; ++k)
        t.shadow[p][c][k] = static_cast<std::int8_t>(
            cell_index(t, t.coord[c].q + (k + 1) * kDirs[p].q,
                       t.coord[c].r + (k + 1) * kDirs[p].r));

  for (int h = 0; h < kNumSizes; ++h)
    for (int c = 0; c < kNumCells; ++c)
      for (int d = 0; d < kNumCells; ++d)
        if (t.dist[c][d] >= 1 && t.dist[c][d] <= h)
          t.seed_range[h][c] |= CellMask{1} << d;
  return t;
}

inline constexpr BoardTables kBoard = make_board_tables();

}  // namespace ps
