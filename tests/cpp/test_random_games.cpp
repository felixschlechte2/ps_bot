// Smoke test: random games run to completion and keep basic invariants.
#include <random>

#include "check.hpp"
#include "ps/actions.hpp"

using namespace ps;

int main() {
  std::mt19937 rng(42);
  ActionList actions;
  for (int n = kMinPlayers; n <= kMaxPlayers; ++n) {
    const RulesConfig cfg = default_config(n);
    for (int game = 0; game < 200; ++game) {
      State s = new_game(cfg);
      int steps = 0;
      while (s.phase != Phase::kGameOver && steps < 100000) {
        legal_actions(s, cfg, actions);
        CHECK(actions.size > 0);
        apply_action(s, cfg, actions.items[rng() % actions.size]);
        ++steps;
        const char* problem = check_invariants(s, cfg);
        if (problem) std::fprintf(stderr, "invariant: %s\n", problem);
        CHECK(problem == nullptr);
      }
      CHECK(s.phase == Phase::kGameOver);
      CHECK_EQ(s.round, cfg.num_rounds());
    }
  }
  return TEST_MAIN_RESULT();
}
