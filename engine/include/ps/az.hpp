// AlphaZero search (PUCT guided by a neural network) and a self-play pool that
// runs many games in parallel. The network itself lives in Python: searches
// collect leaf positions, Python evaluates them in one batch and delivers
// policy logits and values back. See docs/ALPHAZERO.md.
#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "ps/actions.hpp"
#include "ps/encode.hpp"

namespace ps {

struct AzConfig {
  int simulations = 200;           // root visits per decision
  double c_puct = 1.25;            // exploration (values are win chances in [0, 1])
  double fpu_reduction = 0.1;      // value of unvisited children: parent value minus this
  double dirichlet_alpha_total = 10.0;  // root noise: alpha = total / legal actions
  double dirichlet_eps = 0.25;
  bool add_noise = false;          // root noise (self-play only)
  bool reuse_tree = true;
};

// Search tree for one game. Usage per decision:
//   set_root(state); while (root_visits() < simulations) { collect(); evaluate
//   pending_state(i) with the network; deliver(); } choose();
class AzSearch {
 public:
  AzSearch(AzConfig config, std::uint64_t seed);

  // Position to search next; keeps the subtree if it is the current root or
  // reached from it by one action.
  void set_root(const State& s, const RulesConfig& cfg);
  const State& root_state() const { return root_state_; }
  const RulesConfig& rules() const { return cfg_; }
  void set_noise(bool on) { config_.add_noise = on; }
  bool has_choice() const;  // more than one legal action at the root
  int root_visits() const { return nodes_[0].visits; }

  // Runs selections until `max_leaves` leaves wait for an evaluation or the
  // root has `max_visits` visits. Finished games are scored directly.
  // Returns the number of pending leaves.
  int collect(int max_leaves, int max_visits);
  int num_pending() const { return static_cast<int>(pending_.size()); }
  const State& pending_state(int i) const { return pending_[i].state; }

  // logits: [num_pending x kNumActions] in the canonical frame of each leaf;
  // values: [num_pending x kMaxPlayers] win chances per relative seat.
  void deliver(const float* logits, const float* values);

  // Action to play: most visits for temperature 0, otherwise sampled with
  // probability proportional to visits^(1 / temperature).
  Action choose(double temperature);
  // Root visit distribution as (canonical action, probability).
  std::vector<std::pair<Action, float>> visit_policy() const;
  // Estimated win chance per actual player after the most visited action.
  std::vector<double> win_chances() const;
  // Children of the root: (action, visits, prior, value for the player to move).
  struct ChildInfo { Action action; int visits; float prior; double value; };
  std::vector<ChildInfo> root_children() const;
  int tree_size() const { return static_cast<int>(nodes_.size()); }

 private:
  struct Node {
    Action action = 0;
    std::uint8_t mover = 0;
    std::uint8_t expanded = 0;
    std::uint8_t pending = 0;
    std::uint8_t noised = 0;
    std::uint16_t num_children = 0;
    std::int32_t first_child = -1;
    std::int32_t visits = 0;
    float prior = 0;
    std::array<float, kMaxPlayers> value_sum{};
  };
  struct Pending {
    int node;
    std::vector<int> path;
    State state;
  };

  int select_child(int node, int player) const;
  void keep_subtree(int new_root);
  void add_root_noise();
  void backprop(const std::vector<int>& path, const std::array<float, kMaxPlayers>& v, int n);

  AzConfig config_;
  std::mt19937_64 rng_;
  RulesConfig cfg_;
  State root_state_{};
  std::vector<Node> nodes_;
  std::vector<Pending> pending_;
  ActionList actions_;
};

// One finished training position.
struct TrainingSample {
  State state;
  std::uint8_t revolutions = 3;
  std::uint8_t shadow_restriction = 0;
  std::vector<std::pair<Action, float>> policy;  // canonical frame
  std::array<float, kMaxPlayers> win_share{};    // per relative seat
  std::array<float, kMaxPlayers> score{};        // final score per relative seat
  std::array<float, kMaxPlayers> search_value{}; // root win chances per relative seat
};

// Summary of one finished self-play game (for statistics).
struct GameRecord {
  std::uint8_t num_players = 0;
  std::uint8_t winners = 0;     // bit p set if player p won (shared wins set several bits)
  int decisions = 0;            // decisions with more than one legal action
  int full_searches = 0;        // decisions recorded as training samples
  std::array<std::int16_t, kMaxPlayers> score{};  // final score per player (player 0 starts)
};

struct SelfPlayConfig {
  int parallel_games = 64;
  std::vector<int> player_counts = {2};  // chosen at random per game
  int revolutions = 3;
  bool shadow_restriction = false;
  int temperature_moves = 30;  // decisions per game sampled with temperature
  double temperature = 1.0;
  int leaves_per_game = 1;     // leaves collected per game and batch
  // Playout cap randomization (KataGo): a decision gets a full search
  // (search.simulations, root noise, recorded as training sample) with this
  // probability, otherwise a fast search (fast_simulations, no noise, no sample).
  double full_search_prob = 1.0;
  int fast_simulations = 64;
  AzConfig search{};
  std::uint64_t seed = 1;
};

// Plays many games at once. Loop: prepare() -> evaluate the pending positions
// (encode_pending) -> deliver() ... ; take_samples() returns finished data.
class SelfPlayPool {
 public:
  explicit SelfPlayPool(SelfPlayConfig config);

  // Plays moves where searches are finished and collects new leaves.
  // Returns the number of positions to evaluate.
  int prepare();
  void encode_pending(float* cells, float* players, float* global, float* mask) const;
  void deliver(const float* logits, const float* values);

  std::vector<TrainingSample> take_samples();
  std::vector<GameRecord> take_game_records();
  int games_finished() const { return games_finished_; }
  long long decisions() const { return decisions_; }
  long long positions_evaluated() const { return positions_evaluated_; }

 private:
  struct Game {
    RulesConfig cfg;
    State state;
    AzSearch search;
    int decisions = 0;
    bool full = true;  // current decision gets a full search
    std::vector<TrainingSample> samples;  // targets filled in at game end
  };

  void begin_decision(Game& g);
  void start_game(Game& g);
  void play_move(Game& g);
  void finish_game(Game& g);

  SelfPlayConfig config_;
  std::mt19937_64 rng_;
  std::vector<Game> games_;
  std::vector<std::pair<int, int>> pending_;  // (game, leaf index) per batch row
  std::vector<TrainingSample> finished_;
  std::vector<GameRecord> records_;
  int games_finished_ = 0;
  long long decisions_ = 0;
  long long positions_evaluated_ = 0;
};

}  // namespace ps
