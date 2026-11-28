#include "ps/mcts.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace ps {

Rewards terminal_rewards(const State& s, const RulesConfig& cfg, const MctsConfig& mcfg) {
  Rewards r{};
  const int winners = winners_mask(s, cfg);
  const float share = 1.0f / static_cast<float>(std::popcount(static_cast<unsigned>(winners)));
  std::array<int, kMaxPlayers> score{};
  for (int p = 0; p < s.num_players; ++p) score[p] = final_score(s, cfg, p);
  for (int p = 0; p < s.num_players; ++p) {
    const float win = (winners >> p & 1) ? share : 0.0f;
    if (mcfg.score_weight == 0) {
      r[p] = win;
      continue;
    }
    int best_other = -1000;
    for (int q = 0; q < s.num_players; ++q)
      if (q != p) best_other = std::max(best_other, score[q]);
    const double margin = std::clamp((score[p] - best_other) / mcfg.score_scale, -1.0, 1.0);
    r[p] = static_cast<float>((1 - mcfg.score_weight) * win +
                              mcfg.score_weight * (0.5 + 0.5 * margin));
  }
  return r;
}

Mcts::Mcts(MctsConfig config) : config_(config), rng_(config.seed ? config.seed : 1) {}

void Mcts::reset() { nodes_.clear(); }

std::uint64_t Mcts::next_random() {
  rng_ ^= rng_ << 13;
  rng_ ^= rng_ >> 7;
  rng_ ^= rng_ << 17;
  return rng_;
}

std::uint32_t Mcts::random_below(std::uint32_t n) {
  return static_cast<std::uint32_t>((next_random() >> 32) * n >> 32);
}

bool Mcts::try_reuse(const State& root, const RulesConfig& cfg) {
  if (!config_.reuse_tree || nodes_.empty()) return false;
  if (root == root_state_) return true;
  // Typical case: we played one of the root's actions and it is our move again.
  const Node& r = nodes_[0];
  if (!r.expanded) return false;
  for (int i = 0; i < r.num_children; ++i) {
    State next = root_state_;
    apply_action(next, cfg, nodes_[r.first_child + i].action);
    if (next == root) {
      keep_subtree(r.first_child + i);
      return true;
    }
  }
  return false;
}

// Copies the subtree under `new_root` into a fresh node array (breadth first,
// so children stay contiguous) and makes it the root.
void Mcts::keep_subtree(int new_root) {
  std::vector<Node> kept;
  kept.reserve(nodes_.size() / 2);
  kept.push_back(nodes_[new_root]);
  std::vector<int> source{new_root};
  for (std::size_t i = 0; i < kept.size(); ++i) {
    const Node& old = nodes_[source[i]];
    if (!old.expanded) continue;
    kept[i].first_child = static_cast<std::int32_t>(kept.size());
    for (int c = 0; c < old.num_children; ++c) {
      kept.push_back(nodes_[old.first_child + c]);
      source.push_back(old.first_child + c);
    }
  }
  nodes_ = std::move(kept);
}

int Mcts::select_child(int node, int player) const {
  const Node& n = nodes_[node];
  const double log_n = std::log(static_cast<double>(std::max(1, n.visits)));
  int best = n.first_child;
  double best_score = -1e300;
  for (int i = 0; i < n.num_children; ++i) {
    const Node& c = nodes_[n.first_child + i];
    // Children are shuffled on expansion, so the first unvisited one is random.
    if (c.visits == 0) return n.first_child + i;
    const double score = c.value_sum[player] / c.visits +
                         config_.exploration * std::sqrt(log_n / c.visits);
    if (score > best_score) {
      best_score = score;
      best = n.first_child + i;
    }
  }
  return best;
}

void Mcts::expand(int node, const State& s, const RulesConfig& cfg) {
  legal_actions(s, cfg, actions_);
  for (int i = actions_.size - 1; i > 0; --i)
    std::swap(actions_.items[i], actions_.items[random_below(static_cast<std::uint32_t>(i + 1))]);
  const int first = static_cast<int>(nodes_.size());
  for (int i = 0; i < actions_.size; ++i) {
    Node child;
    child.action = actions_.items[i];
    child.mover = s.current_player;
    nodes_.push_back(child);
  }
  // push_back may reallocate: index nodes_ only after it.
  nodes_[node].first_child = first;
  nodes_[node].num_children = static_cast<std::uint16_t>(actions_.size);
  nodes_[node].expanded = 1;
}

Rewards Mcts::evaluate(const State& s, const RulesConfig& cfg) const {
  if (s.phase == Phase::kGameOver) return terminal_rewards(s, cfg, config_);
  std::array<double, kMaxPlayers> rel;
  relative_values(s, cfg, config_.evaluator, rel);
  Rewards r{};
  for (int p = 0; p < s.num_players; ++p)
    r[p] = static_cast<float>(1.0 / (1.0 + std::exp(-rel[p] / config_.eval_scale)));
  return r;
}

Rewards Mcts::rollout(State& s, const RulesConfig& cfg) {
  const auto end_threshold =
      static_cast<std::uint32_t>(config_.rollout_end_turn_prob * 4294967296.0);
  const bool heuristic = config_.use_evaluator;
  const auto greedy_threshold = static_cast<std::uint32_t>(
      (heuristic ? config_.rollout_greedy_prob : 0.0) * 4294967296.0);
  const int stop_round =
      heuristic && config_.rollout_rounds >= 0 ? s.round + config_.rollout_rounds : 1 << 30;
  while (s.phase != Phase::kGameOver) {
    if (s.phase == Phase::kLifeCycle && s.round >= stop_round) return evaluate(s, cfg);
    if (greedy_threshold && (next_random() >> 32) < greedy_threshold) {
      apply_action(s, cfg, greedy_action(s, cfg, config_.evaluator, rng_, greedy_scratch_));
      continue;
    }
    legal_actions(s, cfg, actions_);
    Action a;
    if (s.phase == Phase::kSetup) {
      a = actions_.items[random_below(static_cast<std::uint32_t>(actions_.size))];
    } else if (actions_.size == 1 || (next_random() >> 32) < end_threshold) {
      a = actions_.items[actions_.size - 1];  // end turn is always last
    } else {
      a = actions_.items[random_below(static_cast<std::uint32_t>(actions_.size - 1))];
    }
    apply_action(s, cfg, a);
  }
  return terminal_rewards(s, cfg, config_);
}

Action Mcts::search(const State& root, const RulesConfig& cfg) {
  const auto start = std::chrono::steady_clock::now();
  const bool reused = try_reuse(root, cfg);
  if (!reused) {
    nodes_.clear();
    nodes_.push_back(Node{});
  }
  root_state_ = root;
  const int reused_visits = nodes_[0].visits;

  if (!nodes_[0].expanded) expand(0, root, cfg);
  if (nodes_[0].num_children == 1) {
    fill_stats(0, 0);
    stats_.reused_visits = reused_visits;
    return nodes_[nodes_[0].first_child].action;
  }

  int it = 0;
  for (; it < config_.iterations; ++it) {
    if (config_.time_limit_ms > 0 && (it & 63) == 0) {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start).count();
      if (ms > config_.time_limit_ms) break;
    }
    State s = root;
    int node = 0;
    path_.clear();
    path_.push_back(0);
    while (nodes_[node].expanded && s.phase != Phase::kGameOver) {
      node = select_child(node, s.current_player);
      apply_action(s, cfg, nodes_[node].action);
      path_.push_back(node);
    }
    if (s.phase != Phase::kGameOver) {
      expand(node, s, cfg);
      node = nodes_[node].first_child;  // first child is random after shuffling
      apply_action(s, cfg, nodes_[node].action);
      path_.push_back(node);
    }
    const Rewards r = rollout(s, cfg);
    for (int n : path_) {
      Node& nd = nodes_[n];
      ++nd.visits;
      for (int p = 0; p < s.num_players; ++p) nd.value_sum[p] += r[p];
    }
  }

  const double elapsed =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  fill_stats(it, elapsed);
  stats_.reused_visits = reused_visits;
  return stats_.children.front().action;
}

void Mcts::fill_stats(int iterations, double elapsed_ms) {
  const Node& r = nodes_[0];
  const int me = root_state_.current_player;
  stats_.iterations = iterations;
  stats_.elapsed_ms = elapsed_ms;
  stats_.tree_size = static_cast<int>(nodes_.size());
  stats_.children.clear();
  for (int i = 0; i < r.num_children; ++i) {
    const Node& c = nodes_[r.first_child + i];
    stats_.children.push_back(
        {c.action, c.visits, c.visits ? c.value_sum[me] / c.visits : 0.0});
  }
  // Most visits wins; ties broken by value.
  std::stable_sort(stats_.children.begin(), stats_.children.end(),
                   [](const MctsChildStats& a, const MctsChildStats& b) {
                     return a.visits != b.visits ? a.visits > b.visits : a.value > b.value;
                   });
  stats_.win_chances.clear();
  for (int i = 0; i < r.num_children; ++i) {
    const Node& c = nodes_[r.first_child + i];
    if (c.action != stats_.children.front().action || c.visits == 0) continue;
    for (int p = 0; p < root_state_.num_players; ++p)
      stats_.win_chances.push_back(c.value_sum[p] / c.visits);
  }
}

}  // namespace ps
