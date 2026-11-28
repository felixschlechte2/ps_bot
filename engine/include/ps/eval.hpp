// Linear position evaluation and a greedy one-action lookahead bot.
#pragma once

#include <array>
#include <cstdint>

#include "ps/actions.hpp"
#include "ps/features.hpp"

namespace ps {

inline constexpr int kMaxRounds = 4 * kNumSunPositions;  // advanced variant: 24

// value = sum_i w_i * feature_i, with one weight table per number of rounds
// left (including the current one): weights[k - 1] applies when k rounds are
// left, so weights[0] is the last round. Indexing by rounds left keeps the
// timing meaning ("3 rounds to go") the same for 18- and 24-round games.
struct LinearEval {
  std::array<FeatureVector, kMaxRounds> weights{};

  void set_constant(int feature, double w);
  double value(const FeatureVector& f, int rounds_left) const;
};

// Rounds left including the current one, in [1, kMaxRounds] (setup counts as
// the full game).
int rounds_left(const State& s, const RulesConfig& cfg);

// Game progress in [0, 1] (0 during setup and the first round).
double game_progress(const State& s, const RulesConfig& cfg);

// out[p] = value of p minus the best value among p's opponents. For finished
// games the real final scores are used instead of the evaluation.
void relative_values(const State& s, const RulesConfig& cfg, const LinearEval& eval,
                     std::array<double, kMaxPlayers>& out);

// Picks the action whose resulting position has the highest relative value for
// the player to move; ties are broken by `rng`. `scratch` is a work buffer.
Action greedy_action(const State& s, const RulesConfig& cfg, const LinearEval& eval,
                     std::uint64_t& rng, ActionList& scratch);

}  // namespace ps
