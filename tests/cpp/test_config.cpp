#include "check.hpp"
#include "ps/config.hpp"

int main() {
  for (int n = ps::kMinPlayers; n <= ps::kMaxPlayers; ++n) {
    const ps::RulesConfig cfg = ps::default_config(n);
    CHECK_EQ(cfg.num_players, n);
    CHECK_EQ(cfg.num_rounds(), 18);

    // Piece totals per player: 6 seeds, 8 small, 4 medium, 2 large.
    const int totals[ps::kNumSizes] = {6, 8, 4, 2};
    for (int s = 0; s < ps::kNumSizes; ++s) {
      CHECK_EQ(cfg.column_capacity[s] + cfg.initial_available[s], totals[s]);
      // Prices ascend from bottom to top and unused slots are zero.
      for (int i = 0; i < ps::kMaxColumnCapacity; ++i) {
        if (i < cfg.column_capacity[s]) {
          CHECK(cfg.prices[s][i] > 0);
          if (i > 0) CHECK(cfg.prices[s][i] >= cfg.prices[s][i - 1]);
        } else {
          CHECK_EQ(cfg.prices[s][i], 0);
        }
      }
    }

    // Token piles are sorted descending (highest on top).
    int tokens = 0;
    for (int p = 0; p < ps::kNumLeafTypes; ++p) {
      tokens += cfg.pile_size[p];
      for (int i = 1; i < cfg.pile_size[p]; ++i)
        CHECK(cfg.piles[p][i] <= cfg.piles[p][i - 1]);
    }
    CHECK_EQ(tokens, n == 2 ? 21 : 24);
  }
  return TEST_MAIN_RESULT();
}
