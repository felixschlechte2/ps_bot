#include "ps/az.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

#include "ps/mcts.hpp"

namespace ps {

// --- AzSearch ----------------------------------------------------------------

AzSearch::AzSearch(AzConfig config, std::uint64_t seed) : config_(config), rng_(seed) {
  nodes_.push_back(Node{});
}

void AzSearch::set_root(const State& s, const RulesConfig& cfg) {
  // Reuse only within the same game setup; the old tree belongs to cfg_.
  const bool same_setup = cfg.num_players == cfg_.num_players && cfg.revolutions == cfg_.revolutions &&
                          cfg.shadow_restriction == cfg_.shadow_restriction;
  bool reused = false;
  if (config_.reuse_tree && same_setup && pending_.empty() && nodes_[0].visits > 0) {
    if (s == root_state_) {
      reused = true;
    } else if (nodes_[0].expanded) {
      for (int i = 0; i < nodes_[0].num_children && !reused; ++i) {
        State next = root_state_;
        apply_action(next, cfg_, nodes_[nodes_[0].first_child + i].action);
        if (next == s) {
          keep_subtree(nodes_[0].first_child + i);
          reused = true;
        }
      }
    }
  }
  if (!reused) {
    nodes_.clear();
    nodes_.push_back(Node{});
    pending_.clear();
  }
  cfg_ = cfg;
  root_state_ = s;
  if (config_.add_noise && nodes_[0].expanded && !nodes_[0].noised) add_root_noise();
}

bool AzSearch::has_choice() const {
  if (root_state_.phase == Phase::kGameOver) return false;
  ActionList list;
  legal_actions(root_state_, cfg_, list);
  return list.size > 1;
}

void AzSearch::keep_subtree(int new_root) {
  std::vector<Node> kept;
  kept.reserve(nodes_.size() / 2 + 1);
  kept.push_back(nodes_[new_root]);
  kept[0].noised = 0;  // noise is only applied at the root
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

void AzSearch::add_root_noise() {
  Node& root = nodes_[0];
  if (root.num_children == 0) return;
  const double alpha = config_.dirichlet_alpha_total / root.num_children;
  std::gamma_distribution<double> gamma(alpha, 1.0);
  std::vector<double> noise(root.num_children);
  double sum = 0;
  for (double& x : noise) sum += (x = gamma(rng_));
  for (int i = 0; i < root.num_children; ++i) {
    Node& c = nodes_[root.first_child + i];
    const double eta = sum > 0 ? noise[i] / sum : 1.0 / root.num_children;
    c.prior = static_cast<float>((1 - config_.dirichlet_eps) * c.prior + config_.dirichlet_eps * eta);
  }
  nodes_[0].noised = 1;
}

int AzSearch::select_child(int node, int player) const {
  const Node& n = nodes_[node];
  const double sqrt_n = std::sqrt(static_cast<double>(std::max(1, n.visits)));
  const double parent_q = n.visits > 0 ? n.value_sum[player] / n.visits : 0.5;
  const double fpu = parent_q - config_.fpu_reduction;
  int best = n.first_child;
  double best_score = -1e300;
  for (int i = 0; i < n.num_children; ++i) {
    const Node& c = nodes_[n.first_child + i];
    const double q = c.visits > 0 ? c.value_sum[player] / c.visits : fpu;
    const double score = q + config_.c_puct * c.prior * sqrt_n / (1 + c.visits);
    if (score > best_score) {
      best_score = score;
      best = n.first_child + i;
    }
  }
  return best;
}

void AzSearch::backprop(const std::vector<int>& path, const std::array<float, kMaxPlayers>& v, int n) {
  for (int node : path)
    for (int p = 0; p < n; ++p) nodes_[node].value_sum[p] += v[p];
}

int AzSearch::collect(int max_leaves, int max_visits) {
  if (root_state_.phase == Phase::kGameOver) return num_pending();
  MctsConfig win_only;  // terminal rewards: win share, no score margin
  std::vector<int> path;
  while (num_pending() < max_leaves && nodes_[0].visits < max_visits) {
    State s = root_state_;
    int node = 0;
    path.assign(1, 0);
    ++nodes_[0].visits;  // visits count at selection time (virtual loss)
    bool stop = false;
    while (true) {
      if (s.phase == Phase::kGameOver) {
        const Rewards r = terminal_rewards(s, cfg_, win_only);
        std::array<float, kMaxPlayers> v{};
        for (int p = 0; p < s.num_players; ++p) v[p] = r[p];
        backprop(path, v, s.num_players);
        break;
      }
      Node& nd = nodes_[node];
      if (!nd.expanded) {
        if (nd.pending) {  // same leaf twice in one batch: undo and stop
          for (int x : path) --nodes_[x].visits;
          stop = true;
        } else {
          nd.pending = 1;
          pending_.push_back({node, path, s});
        }
        break;
      }
      node = select_child(node, s.current_player);
      apply_action(s, cfg_, nodes_[node].action);
      ++nodes_[node].visits;
      path.push_back(node);
    }
    if (stop) break;
  }
  return num_pending();
}

void AzSearch::deliver(const float* logits, const float* values) {
  for (std::size_t i = 0; i < pending_.size(); ++i) {
    const Pending& leaf = pending_[i];
    const State& s = leaf.state;
    const float* lg = logits + i * kNumActions;
    const int rot = canonical_rotation(s);
    legal_actions(s, cfg_, actions_);
    // Softmax over the legal actions only.
    float max_logit = -1e30f;
    for (int a = 0; a < actions_.size; ++a)
      max_logit = std::max(max_logit, lg[to_canonical(actions_.items[a], rot)]);
    std::vector<float> prior(actions_.size);
    float sum = 0;
    for (int a = 0; a < actions_.size; ++a)
      sum += (prior[a] = std::exp(lg[to_canonical(actions_.items[a], rot)] - max_logit));
    const int first = static_cast<int>(nodes_.size());
    for (int a = 0; a < actions_.size; ++a) {
      Node child;
      child.action = actions_.items[a];
      child.mover = s.current_player;
      child.prior = prior[a] / sum;
      nodes_.push_back(child);
    }
    Node& nd = nodes_[leaf.node];
    nd.first_child = first;
    nd.num_children = static_cast<std::uint16_t>(actions_.size);
    nd.expanded = 1;
    nd.pending = 0;
    if (leaf.node == 0 && config_.add_noise) add_root_noise();

    // Values come per relative seat; store them per actual player.
    std::array<float, kMaxPlayers> v{};
    const float* val = values + i * kMaxPlayers;
    for (int k = 0; k < s.num_players; ++k) v[seat_player(s, k)] = val[k];
    backprop(leaf.path, v, s.num_players);
  }
  pending_.clear();
}

Action AzSearch::choose(double temperature) {
  const Node& r = nodes_[0];
  int best = r.first_child;
  for (int i = 0; i < r.num_children; ++i) {
    const Node& c = nodes_[r.first_child + i];
    const Node& b = nodes_[best];
    if (c.visits > b.visits || (c.visits == b.visits && c.prior > b.prior)) best = r.first_child + i;
  }
  if (temperature <= 0) return nodes_[best].action;
  std::vector<double> weight(r.num_children);
  double sum = 0;
  for (int i = 0; i < r.num_children; ++i)
    sum += (weight[i] = std::pow(nodes_[r.first_child + i].visits, 1.0 / temperature));
  if (sum <= 0) return nodes_[best].action;
  double x = std::uniform_real_distribution<double>(0, sum)(rng_);
  for (int i = 0; i < r.num_children; ++i) {
    if ((x -= weight[i]) <= 0) return nodes_[r.first_child + i].action;
  }
  return nodes_[r.first_child + r.num_children - 1].action;
}

std::vector<std::pair<Action, float>> AzSearch::visit_policy() const {
  const Node& r = nodes_[0];
  const int rot = canonical_rotation(root_state_);
  int total = 0;
  for (int i = 0; i < r.num_children; ++i) total += nodes_[r.first_child + i].visits;
  std::vector<std::pair<Action, float>> out;
  for (int i = 0; i < r.num_children; ++i) {
    const Node& c = nodes_[r.first_child + i];
    if (c.visits > 0) out.emplace_back(to_canonical(c.action, rot), static_cast<float>(c.visits) / total);
  }
  return out;
}

std::vector<AzSearch::ChildInfo> AzSearch::root_children() const {
  const Node& r = nodes_[0];
  const int me = root_state_.current_player;
  std::vector<ChildInfo> out;
  for (int i = 0; i < r.num_children; ++i) {
    const Node& c = nodes_[r.first_child + i];
    out.push_back({c.action, c.visits, c.prior, c.visits ? c.value_sum[me] / c.visits : 0.0});
  }
  std::sort(out.begin(), out.end(),
            [](const ChildInfo& a, const ChildInfo& b) { return a.visits > b.visits; });
  return out;
}

std::vector<double> AzSearch::win_chances() const {
  const Node& r = nodes_[0];
  int best = -1;
  for (int i = 0; i < r.num_children; ++i) {
    const int c = r.first_child + i;
    if (best < 0 || nodes_[c].visits > nodes_[best].visits) best = c;
  }
  std::vector<double> out;
  if (best < 0 || nodes_[best].visits == 0) return out;
  for (int p = 0; p < root_state_.num_players; ++p)
    out.push_back(nodes_[best].value_sum[p] / nodes_[best].visits);
  return out;
}

// --- SelfPlayPool ------------------------------------------------------------

SelfPlayPool::SelfPlayPool(SelfPlayConfig config) : config_(config), rng_(config.seed) {
  AzConfig search = config_.search;
  search.add_noise = true;
  for (int i = 0; i < config_.parallel_games; ++i) {
    games_.push_back(Game{RulesConfig{}, State{}, AzSearch(search, rng_()), 0, true, {}});
    start_game(games_.back());
  }
}

void SelfPlayPool::start_game(Game& g) {
  const auto& counts = config_.player_counts;
  const int n = counts[std::uniform_int_distribution<std::size_t>(0, counts.size() - 1)(rng_)];
  g.cfg = default_config(n);
  g.cfg.revolutions = config_.revolutions;
  g.cfg.shadow_restriction = config_.shadow_restriction;
  g.state = new_game(g.cfg);
  g.decisions = 0;
  g.samples.clear();
  begin_decision(g);
  g.search.set_root(g.state, g.cfg);
}

void SelfPlayPool::begin_decision(Game& g) {
  g.full = config_.full_search_prob >= 1.0 ||
           std::uniform_real_distribution<double>(0, 1)(rng_) < config_.full_search_prob;
  g.search.set_noise(g.full);
}

void SelfPlayPool::play_move(Game& g) {
  Action a;
  if (g.search.has_choice()) {
    if (g.full) {
      TrainingSample sample;
      sample.state = g.state;
      sample.revolutions = static_cast<std::uint8_t>(g.cfg.revolutions);
      sample.shadow_restriction = g.cfg.shadow_restriction ? 1 : 0;
      sample.policy = g.search.visit_policy();
      const std::vector<double> wc = g.search.win_chances();
      for (int k = 0; k < g.state.num_players && !wc.empty(); ++k)
        sample.search_value[k] = static_cast<float>(wc[seat_player(g.state, k)]);
      g.samples.push_back(std::move(sample));
    }
    a = g.search.choose(g.decisions < config_.temperature_moves ? config_.temperature : 0.0);
    ++g.decisions;
    ++decisions_;
  } else {
    ActionList list;
    legal_actions(g.state, g.cfg, list);
    a = list.items[0];
  }
  apply_action(g.state, g.cfg, a);
  if (g.state.phase == Phase::kGameOver) {
    finish_game(g);
    start_game(g);
  } else {
    begin_decision(g);
    g.search.set_root(g.state, g.cfg);
  }
}

void SelfPlayPool::finish_game(Game& g) {
  const int n = g.state.num_players;
  const int winners = winners_mask(g.state, g.cfg);
  GameRecord record;
  record.num_players = static_cast<std::uint8_t>(n);
  record.winners = static_cast<std::uint8_t>(winners);
  record.decisions = g.decisions;
  record.full_searches = static_cast<int>(g.samples.size());
  for (int p = 0; p < n; ++p) record.score[p] = static_cast<std::int16_t>(final_score(g.state, g.cfg, p));
  records_.push_back(record);
  const int count = std::popcount(static_cast<unsigned>(winners));
  for (TrainingSample& sample : g.samples) {
    for (int k = 0; k < n; ++k) {
      const int p = seat_player(sample.state, k);
      sample.win_share[k] = (winners >> p & 1) ? 1.0f / count : 0.0f;
      sample.score[k] = static_cast<float>(final_score(g.state, g.cfg, p));
    }
    finished_.push_back(std::move(sample));
  }
  g.samples.clear();
  ++games_finished_;
}

int SelfPlayPool::prepare() {
  pending_.clear();
  for (int gi = 0; gi < static_cast<int>(games_.size()); ++gi) {
    Game& g = games_[gi];
    // Play moves until this game needs evaluations again.
    for (int guard = 0; guard < 10000; ++guard) {
      const int target = g.full ? config_.search.simulations : config_.fast_simulations;
      if (!g.search.has_choice() || g.search.root_visits() >= target) {
        play_move(g);
        continue;
      }
      if (g.search.collect(config_.leaves_per_game, target) > 0) break;
    }
    for (int i = 0; i < g.search.num_pending(); ++i) pending_.emplace_back(gi, i);
  }
  return static_cast<int>(pending_.size());
}

void SelfPlayPool::encode_pending(float* cells, float* players, float* global, float* mask) const {
  for (std::size_t row = 0; row < pending_.size(); ++row) {
    const Game& g = games_[pending_[row].first];
    encode_state(g.search.pending_state(pending_[row].second), g.cfg,
                 cells + row * kNumCells * kCellFeatures, players + row * kMaxPlayers * kPlayerFeatures,
                 global + row * kGlobalFeatures, mask + row * kMaxPlayers);
  }
}

void SelfPlayPool::deliver(const float* logits, const float* values) {
  positions_evaluated_ += static_cast<long long>(pending_.size());
  // Rows of one game are consecutive and in leaf order.
  std::size_t row = 0;
  while (row < pending_.size()) {
    const int gi = pending_[row].first;
    games_[gi].search.deliver(logits + row * kNumActions, values + row * kMaxPlayers);
    while (row < pending_.size() && pending_[row].first == gi) ++row;
  }
  pending_.clear();
}

std::vector<GameRecord> SelfPlayPool::take_game_records() {
  std::vector<GameRecord> out;
  out.swap(records_);
  return out;
}

std::vector<TrainingSample> SelfPlayPool::take_samples() {
  std::vector<TrainingSample> out;
  out.swap(finished_);
  return out;
}

}  // namespace ps
