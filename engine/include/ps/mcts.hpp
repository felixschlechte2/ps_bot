// Monte Carlo Tree Search over single actions (a turn is a sequence of actions
// by the same player). Multiplayer: every node keeps one value per player and
// each player maximizes their own value (max-n). Rollouts are random.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <vector>

#include "ps/actions.hpp"
#include "ps/eval.hpp"

namespace ps {

struct MctsConfig {
  int iterations = 5000;
  double time_limit_ms = 0;  // stop early once exceeded; 0 = no limit
  double exploration = 1.0;  // UCT constant (rewards are in [0, 1])
  // Rollout policy: end the turn with this probability whenever other
  // actions exist. 0 = rollout players spend their light until nothing is
  // affordable. Measured with tools/arena.py: 0 beats 0.1 (59%) and 0.1 beats
  // 0.3 (82%); with 0.3, more iterations even made the bot weaker, because
  // light-hoarding random rollouts misjudge positions.
  double rollout_end_turn_prob = 0.0;
  // Reward = (1 - score_weight) * win share + score_weight * score margin,
  // the margin to the best opponent mapped from [-score_scale, score_scale]
  // to [0, 1].
  double score_weight = 0.0;
  double score_scale = 20.0;
  bool reuse_tree = true;
  std::uint64_t seed = 1;

  // Heuristic options (need use_evaluator = true):
  // - rollout_greedy_prob: chance that a rollout step plays the greedy action
  //   of `evaluator` instead of a random one (slower, better rollouts).
  // - rollout_rounds: stop rollouts after this many round ends and score the
  //   position with the evaluator instead (-1 = play to the end; 0 = score
  //   the leaf directly). Reward = sigmoid(relative value / eval_scale).
  bool use_evaluator = false;
  LinearEval evaluator;
  double rollout_greedy_prob = 0.0;
  int rollout_rounds = -1;
  double eval_scale = 10.0;
};

struct MctsChildStats {
  Action action;
  int visits;
  double value;  // mean reward of the player to move at the root
};

struct MctsStats {
  int iterations = 0;
  int reused_visits = 0;  // root visits carried over from the previous search
  int tree_size = 0;
  double elapsed_ms = 0;
  std::vector<MctsChildStats> children;  // sorted by visits, descending
  // Estimated win chance of every player after the chosen action (mean reward
  // in its node); empty if that action was never simulated.
  std::vector<double> win_chances;
};

using Rewards = std::array<float, kMaxPlayers>;

// Rewards of a finished game for every player.
Rewards terminal_rewards(const State& s, const RulesConfig& cfg, const MctsConfig& mcfg);

class Mcts {
 public:
  explicit Mcts(MctsConfig config = {});

  // Returns the action to play in `root` (which must not be finished).
  Action search(const State& root, const RulesConfig& cfg);

  const MctsStats& stats() const { return stats_; }
  const MctsConfig& config() const { return config_; }
  void reset();

 private:
  struct Node {
    Action action = 0;         // action leading to this node
    std::uint8_t mover = 0;    // player who chose that action
    std::uint8_t expanded = 0;
    std::uint16_t num_children = 0;
    std::int32_t first_child = -1;
    std::int32_t visits = 0;
    Rewards value_sum{};
  };

  std::uint64_t next_random();
  std::uint32_t random_below(std::uint32_t n);
  bool try_reuse(const State& root, const RulesConfig& cfg);
  void keep_subtree(int new_root);
  int select_child(int node, int player) const;
  void expand(int node, const State& s, const RulesConfig& cfg);
  // Plays the rollout and returns the rewards (terminal or evaluated).
  Rewards rollout(State& s, const RulesConfig& cfg);
  Rewards evaluate(const State& s, const RulesConfig& cfg) const;
  void fill_stats(int iterations, double elapsed_ms);

  MctsConfig config_;
  std::uint64_t rng_;
  std::vector<Node> nodes_;  // nodes_[0] is the root
  State root_state_{};
  ActionList actions_;
  ActionList greedy_scratch_;
  std::vector<int> path_;
  MctsStats stats_;
};

}  // namespace ps
