// Linear position evaluation and a greedy one-action lookahead bot.
#pragma once

#include <array>
#include <cstdint>

#include "ps/actions.hpp"
#include "ps/features.hpp"

namespace ps {

// value = sum_i w_i * feature_i, with weights interpolated linearly from
// `start` (first round) to `end` (last round).
struct LinearEval {
  FeatureVector start{};
  FeatureVector end{};

  double value(const FeatureVector& f, double progress) const;
};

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
