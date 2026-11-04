// Random-playout benchmark: games and actions per second on one thread.
// Usage: bench_random [num_players] [num_games] [end_turn_percent]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "ps/actions.hpp"

using namespace ps;

namespace {

struct XorShift64 {
  std::uint64_t s;
  std::uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  std::uint32_t below(std::uint32_t n) {
    return static_cast<std::uint32_t>((next() >> 32) * n >> 32);
  }
};

}  // namespace

int main(int argc, char** argv) {
  const int num_players = argc > 1 ? std::atoi(argv[1]) : 2;
  const int num_games = argc > 2 ? std::atoi(argv[2]) : 100000;
  // Chance to end the turn when other actions exist; uniform random play
  // ends turns too rarely to be realistic, always ending them is too cheap.
  const int end_percent = argc > 3 ? std::atoi(argv[3]) : 30;

  const RulesConfig cfg = default_config(num_players);
  XorShift64 rng{0x9E3779B97F4A7C15ull};
  ActionList actions;
  std::uint64_t total_actions = 0;
  std::uint64_t checksum = 0;

  const auto start = std::chrono::steady_clock::now();
  for (int g = 0; g < num_games; ++g) {
    State s = new_game(cfg);
    while (s.phase != Phase::kGameOver) {
      legal_actions(s, cfg, actions);
      Action a;
      // The end-turn action is always last in the list.
      if (actions.size == 1 || rng.below(100) < static_cast<std::uint32_t>(end_percent))
        a = actions.items[actions.size - 1];
      else
        a = actions.items[rng.below(static_cast<std::uint32_t>(actions.size - 1))];
      if (s.phase == Phase::kSetup) a = actions.items[rng.below(actions.size)];
      apply_action(s, cfg, a);
      ++total_actions;
    }
    checksum += static_cast<std::uint64_t>(winners_mask(s, cfg));
  }
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  std::printf("players=%d games=%d end_turn=%d%%\n", num_players, num_games, end_percent);
  std::printf("time        %.3f s\n", secs);
  std::printf("games/s     %.0f\n", num_games / secs);
  std::printf("actions/s   %.0f\n", total_actions / secs);
  std::printf("actions/game %.1f (checksum %llu)\n",
              static_cast<double>(total_actions) / num_games,
              static_cast<unsigned long long>(checksum));
  return 0;
}
