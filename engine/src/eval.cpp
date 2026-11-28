#include "ps/eval.hpp"

#include <algorithm>

namespace ps {

namespace {

// Relative values of finished games: score difference, scaled so that it
// dominates any evaluation of an unfinished position.
constexpr double kFinishedScale = 1000.0;

std::uint64_t next_random(std::uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

}  // namespace

void LinearEval::set_constant(int feature, double w) {
  for (FeatureVector& row : weights) row[feature] = w;
}

double LinearEval::value(const FeatureVector& f, int rounds_left) const {
  const FeatureVector& w = weights[std::clamp(rounds_left, 1, kMaxRounds) - 1];
  double v = 0;
  for (int i = 0; i < kNumFeatures; ++i) v += w[i] * f[i];
  return v;
}

int rounds_left(const State& s, const RulesConfig& cfg) {
  const int left = s.phase == Phase::kSetup ? cfg.num_rounds() : cfg.num_rounds() - s.round;
  return std::clamp(left, 1, kMaxRounds);
}

double game_progress(const State& s, const RulesConfig& cfg) {
  if (s.phase == Phase::kSetup) return 0;
  return std::min(1.0, static_cast<double>(s.round) / std::max(1, cfg.num_rounds() - 1));
}

void relative_values(const State& s, const RulesConfig& cfg, const LinearEval& eval,
                     std::array<double, kMaxPlayers>& out) {
  std::array<double, kMaxPlayers> v{};
  if (s.phase == Phase::kGameOver) {
    const int winners = winners_mask(s, cfg);
    for (int p = 0; p < s.num_players; ++p)
      // The winner bonus makes tie-breaks count; scores order the rest.
      v[p] = kFinishedScale * (final_score(s, cfg, p) + ((winners >> p & 1) ? 0.5 : 0.0));
  } else {
    AllFeatures f;
    compute_features(s, cfg, f);
    const int left = rounds_left(s, cfg);
    for (int p = 0; p < s.num_players; ++p) v[p] = eval.value(f[p], left);
  }
  out.fill(0);
  for (int p = 0; p < s.num_players; ++p) {
    double best_other = -1e300;
    for (int q = 0; q < s.num_players; ++q)
      if (q != p) best_other = std::max(best_other, v[q]);
    out[p] = v[p] - best_other;
  }
}

Action greedy_action(const State& s, const RulesConfig& cfg, const LinearEval& eval,
                     std::uint64_t& rng, ActionList& scratch) {
  legal_actions(s, cfg, scratch);
  const int me = s.current_player;
  std::array<double, kMaxPlayers> rel;
  Action best = scratch.items[0];
  double best_value = -1e300;
  int ties = 0;
  for (int i = 0; i < scratch.size; ++i) {
    State next = s;
    apply_action(next, cfg, scratch.items[i]);
    relative_values(next, cfg, eval, rel);
    if (rel[me] > best_value + 1e-9) {
      best_value = rel[me];
      best = scratch.items[i];
      ties = 1;
    } else if (rel[me] > best_value - 1e-9) {
      // Reservoir sampling among equally good actions.
      ++ties;
      if (next_random(rng) % ties == 0) best = scratch.items[i];
    }
  }
  return best;
}

}  // namespace ps
