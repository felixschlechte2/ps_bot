#include <bit>

#include "check.hpp"
#include "ps/board.hpp"

using ps::kBoard;

int main() {
  // Ring sizes: 1, 6, 12, 18.
  int ring_count[4] = {0, 0, 0, 0};
  for (int c = 0; c < ps::kNumCells; ++c) ++ring_count[kBoard.ring[c]];
  CHECK_EQ(ring_count[0], 1);
  CHECK_EQ(ring_count[1], 6);
  CHECK_EQ(ring_count[2], 12);
  CHECK_EQ(ring_count[3], 18);
  CHECK_EQ(std::popcount(kBoard.edge_mask), 18);
  CHECK_EQ(std::popcount(kBoard.all_mask), 37);

  const int center = ps::cell_index(kBoard, 0, 0);
  CHECK(center != ps::kNoCell);
  CHECK_EQ(kBoard.leaves[center], 4);

  // Distance is symmetric and zero only on the diagonal.
  for (int a = 0; a < ps::kNumCells; ++a)
    for (int b = 0; b < ps::kNumCells; ++b) {
      CHECK_EQ(kBoard.dist[a][b], kBoard.dist[b][a]);
      CHECK_EQ(kBoard.dist[a][b] == 0, a == b);
    }

  // Seeding ranges from the center: 6, 18, 36 spaces.
  CHECK_EQ(std::popcount(kBoard.seed_range[0][center]), 0);
  CHECK_EQ(std::popcount(kBoard.seed_range[1][center]), 6);
  CHECK_EQ(std::popcount(kBoard.seed_range[2][center]), 18);
  CHECK_EQ(std::popcount(kBoard.seed_range[3][center]), 36);

  // Shadows: from the center every direction reaches 3 spaces at distance 1..3;
  // shadow lines stop at the edge and never come back.
  for (int p = 0; p < ps::kNumSunPositions; ++p) {
    for (int k = 0; k < ps::kMaxShadowLength; ++k) {
      const int s = kBoard.shadow[p][center][k];
      CHECK(s != ps::kNoCell);
      CHECK_EQ(kBoard.dist[center][s], k + 1);
    }
    for (int c = 0; c < ps::kNumCells; ++c) {
      bool ended = false;
      for (int k = 0; k < ps::kMaxShadowLength; ++k) {
        const int s = kBoard.shadow[p][c][k];
        if (s == ps::kNoCell) {
          ended = true;
        } else {
          CHECK(!ended);
          CHECK_EQ(kBoard.dist[c][s], k + 1);
        }
      }
    }
  }
  // Opposite sun positions shade opposite neighbours.
  for (int p = 0; p < 3; ++p) {
    const int a = kBoard.shadow[p][center][0];
    const int b = kBoard.shadow[p + 3][center][0];
    CHECK_EQ(kBoard.dist[a][b], 2);
  }
  return TEST_MAIN_RESULT();
}
