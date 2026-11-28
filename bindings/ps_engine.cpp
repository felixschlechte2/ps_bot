// Python bindings for the C++ engine (module `ps_engine`).
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ps/actions.hpp"
#include "ps/eval.hpp"
#include "ps/features.hpp"
#include "ps/mcts.hpp"

namespace nb = nanobind;
using namespace ps;

namespace {

// A game together with its rules, so Python never has to pass the config.
struct Game {
  RulesConfig cfg;
  State state;

  Game(int num_players, int revolutions, bool shadow_restriction) {
    if (num_players < kMinPlayers || num_players > kMaxPlayers)
      throw std::invalid_argument("num_players must be between 2 and 4");
    cfg = default_config(num_players);
    cfg.revolutions = revolutions;
    cfg.shadow_restriction = shadow_restriction;
    state = new_game(cfg);
  }

  std::vector<int> legal_actions() const {
    ActionList list;
    ps::legal_actions(state, cfg, list);
    return {list.items.begin(), list.items.begin() + list.size};
  }

  void apply(int action) {
    ActionList list;
    ps::legal_actions(state, cfg, list);
    for (int i = 0; i < list.size; ++i) {
      if (list.items[i] == action) {
        apply_action(state, cfg, static_cast<Action>(action));
        return;
      }
    }
    throw std::invalid_argument("illegal action " + std::to_string(action));
  }

  std::string phase() const {
    switch (state.phase) {
      case Phase::kSetup: return "setup";
      case Phase::kLifeCycle: return "life_cycle";
      case Phase::kGameOver: return "game_over";
    }
    return "?";
  }

  std::vector<std::optional<std::pair<int, int>>> cells() const {
    std::vector<std::optional<std::pair<int, int>>> out(kNumCells);
    for (int c = 0; c < kNumCells; ++c)
      if (state.cells[c] != kEmptyCell)
        out[c] = std::pair{piece_owner(state.cells[c]), piece_size(state.cells[c])};
    return out;
  }

  std::vector<int> locked() const {
    std::vector<int> out;
    for (int c = 0; c < kNumCells; ++c)
      if (state.locked >> c & 1) out.push_back(c);
    return out;
  }

  nb::dict player(int p) const {
    if (p < 0 || p >= cfg.num_players) throw std::out_of_range("player");
    const PlayerState& ps = state.players[p];
    nb::dict d;
    d["light"] = ps.light;
    d["on_player_board"] = std::vector<int>(ps.on_player_board.begin(), ps.on_player_board.end());
    d["available"] = std::vector<int>(ps.available.begin(), ps.available.end());
    d["score"] = ps.score;
    return d;
  }

  std::vector<int> final_scores() const {
    std::vector<int> out;
    for (int p = 0; p < cfg.num_players; ++p) out.push_back(final_score(state, cfg, p));
    return out;
  }

  std::vector<int> shadow_heights() const {
    std::array<std::uint8_t, kNumCells> shadow;
    compute_shadow_heights(state, state.sun, shadow);
    return {shadow.begin(), shadow.end()};
  }

  std::optional<int> buy_price(int p, int size) const {
    if (p < 0 || p >= cfg.num_players || size < 0 || size >= kNumSizes)
      throw std::out_of_range("player or size");
    if (state.players[p].on_player_board[size] == 0) return std::nullopt;
    return ps::buy_price(state, cfg, p, size);
  }

  // Rule constants the UI needs to draw player boards and token piles.
  nb::dict rules() const {
    nb::dict d;
    d["num_players"] = cfg.num_players;
    d["num_rounds"] = cfg.num_rounds();
    d["shadow_restriction"] = cfg.shadow_restriction;
    d["light_cap"] = cfg.light_cap;
    d["plant_cost"] = cfg.plant_cost;
    d["harvest_cost"] = cfg.harvest_cost;
    d["grow_cost"] = std::vector<int>(cfg.grow_cost.begin(), cfg.grow_cost.end());
    std::vector<std::vector<int>> prices, piles;
    for (int k = 0; k < kNumSizes; ++k)
      prices.emplace_back(cfg.prices[k].begin(), cfg.prices[k].begin() + cfg.column_capacity[k]);
    for (int i = 0; i < kNumLeafTypes; ++i)
      piles.emplace_back(cfg.piles[i].begin(), cfg.piles[i].begin() + cfg.pile_size[i]);
    d["prices"] = prices;
    d["piles"] = piles;
    return d;
  }

  // features()[p][i] = feature i (see FEATURE_NAMES) of player p.
  std::vector<std::vector<double>> features() const {
    AllFeatures f;
    compute_features(state, cfg, f);
    std::vector<std::vector<double>> out;
    for (int p = 0; p < cfg.num_players; ++p) out.emplace_back(f[p].begin(), f[p].end());
    return out;
  }

  double progress() const { return game_progress(state, cfg); }

  std::vector<int> winners() const {
    const int mask = winners_mask(state, cfg);
    std::vector<int> out;
    for (int p = 0; p < cfg.num_players; ++p)
      if (mask >> p & 1) out.push_back(p);
    return out;
  }
};

// table[k] = weights (one per feature) when k + 1 rounds are left.
LinearEval make_eval(const std::vector<std::vector<double>>& table) {
  if (table.size() != kMaxRounds)
    throw std::invalid_argument("weight table needs " + std::to_string(kMaxRounds) +
                                " rows (one per number of rounds left)");
  LinearEval e;
  for (int k = 0; k < kMaxRounds; ++k) {
    if (table[k].size() != kNumFeatures)
      throw std::invalid_argument("each row needs one weight per feature (" +
                                  std::to_string(kNumFeatures) + ")");
    std::copy(table[k].begin(), table[k].end(), e.weights[k].begin());
  }
  return e;
}

struct Greedy {
  LinearEval eval;
  std::uint64_t rng;
  ActionList scratch;
};

nb::dict mcts_stats(const Mcts& m) {
  const MctsStats& st = m.stats();
  nb::dict d;
  d["iterations"] = st.iterations;
  d["reused_visits"] = st.reused_visits;
  d["tree_size"] = st.tree_size;
  d["elapsed_ms"] = st.elapsed_ms;
  nb::list children;
  for (const MctsChildStats& c : st.children) {
    nb::dict cd;
    cd["action"] = static_cast<int>(c.action);
    cd["visits"] = c.visits;
    cd["value"] = c.value;
    children.append(cd);
  }
  d["children"] = children;
  d["win_chances"] = st.win_chances;
  return d;
}

// Same tuple format as reference/ps_reference.py.
nb::tuple describe_action(int a) {
  if (a < 0 || a >= kNumActions) throw std::out_of_range("action");
  if (a == kEndTurn) return nb::make_tuple("end");
  if (a < kSetupBase) return nb::make_tuple("buy", a - kBuyBase);
  if (a < kGrowBase) return nb::make_tuple("setup", a - kSetupBase);
  if (a < kHarvestBase) return nb::make_tuple("grow", a - kGrowBase);
  if (a < kPlantBase) return nb::make_tuple("harvest", a - kHarvestBase);
  return nb::make_tuple("plant", (a - kPlantBase) / kNumCells, (a - kPlantBase) % kNumCells);
}

}  // namespace

NB_MODULE(ps_engine, m) {
  m.doc() = "Fast Photosynthesis game engine";
  m.attr("NUM_ACTIONS") = kNumActions;
  m.attr("NUM_CELLS") = kNumCells;
  {
    std::vector<std::string> names(kFeatureNames.begin(), kFeatureNames.end());
    m.attr("FEATURE_NAMES") = names;
    m.attr("MAX_ROUNDS") = kMaxRounds;
  }
  m.def("describe_action", &describe_action);
  m.def("cell_coord", [](int c) {
    if (c < 0 || c >= kNumCells) throw std::out_of_range("cell");
    return std::pair{kBoard.coord[c].q, kBoard.coord[c].r};
  });

  nb::class_<Mcts>(m, "Mcts")
      .def(
          "__init__",
          [](Mcts* self, int iterations, double time_limit_ms, double exploration,
             double rollout_end_turn_prob, double score_weight, double score_scale,
             bool reuse_tree, std::uint64_t seed,
             std::optional<std::vector<std::vector<double>>> eval_weights,
             double rollout_greedy_prob,
             int rollout_rounds, double eval_scale) {
            MctsConfig c;
            c.iterations = iterations;
            c.time_limit_ms = time_limit_ms;
            c.exploration = exploration;
            c.rollout_end_turn_prob = rollout_end_turn_prob;
            c.score_weight = score_weight;
            c.score_scale = score_scale;
            c.reuse_tree = reuse_tree;
            c.seed = seed;
            if (eval_weights) {
              c.use_evaluator = true;
              c.evaluator = make_eval(*eval_weights);
            } else if (rollout_greedy_prob > 0 || rollout_rounds >= 0) {
              throw std::invalid_argument("rollout_greedy_prob / rollout_rounds need eval weights");
            }
            c.rollout_greedy_prob = rollout_greedy_prob;
            c.rollout_rounds = rollout_rounds;
            c.eval_scale = eval_scale;
            new (self) Mcts(c);
          },
          nb::arg("iterations") = 5000, nb::arg("time_limit_ms") = 0.0,
          nb::arg("exploration") = 1.0, nb::arg("rollout_end_turn_prob") = 0.0,
          nb::arg("score_weight") = 0.0, nb::arg("score_scale") = 20.0,
          nb::arg("reuse_tree") = true, nb::arg("seed") = 1,
          nb::arg("eval_weights") = nb::none(),
          nb::arg("rollout_greedy_prob") = 0.0, nb::arg("rollout_rounds") = -1,
          nb::arg("eval_scale") = 10.0)
      .def(
          "search",
          [](Mcts& m, const Game& g) {
            if (g.state.phase == Phase::kGameOver) throw std::invalid_argument("game is over");
            return static_cast<int>(m.search(g.state, g.cfg));
          },
          nb::call_guard<nb::gil_scoped_release>())
      .def("stats", &mcts_stats)
      .def("reset", &Mcts::reset);

  nb::class_<Greedy>(m, "Greedy")
      .def(
          "__init__",
          [](Greedy* self, const std::vector<std::vector<double>>& weights, std::uint64_t seed) {
            new (self) Greedy{make_eval(weights), seed ? seed : 1, {}};
          },
          nb::arg("weights"), nb::arg("seed") = 1)
      .def("choose", [](Greedy& g, const Game& game) {
        if (game.state.phase == Phase::kGameOver) throw std::invalid_argument("game is over");
        return static_cast<int>(greedy_action(game.state, game.cfg, g.eval, g.rng, g.scratch));
      });

  nb::class_<Game>(m, "Game")
      .def(nb::init<int, int, bool>(), nb::arg("num_players") = 2, nb::arg("revolutions") = 3,
           nb::arg("shadow_restriction") = false)
      .def("legal_actions", &Game::legal_actions)
      .def("apply", &Game::apply)
      .def("clone", [](const Game& g) { return Game(g); })
      .def("cells", &Game::cells)
      .def("locked", &Game::locked)
      .def("player", &Game::player)
      .def("final_scores", &Game::final_scores)
      .def("winners", &Game::winners)
      .def("features", &Game::features)
      .def("progress", &Game::progress)
      .def("shadow_heights", &Game::shadow_heights)
      .def("buy_price", &Game::buy_price)
      .def("rules", &Game::rules)
      .def_prop_ro("phase", &Game::phase)
      .def_prop_ro("num_players", [](const Game& g) { return g.cfg.num_players; })
      .def_prop_ro("current_player", [](const Game& g) { return g.state.current_player; })
      .def_prop_ro("first_player", [](const Game& g) { return g.state.first_player; })
      .def_prop_ro("round", [](const Game& g) { return g.state.round; })
      .def_prop_ro("sun", [](const Game& g) { return g.state.sun; })
      .def_prop_ro("turns_done", [](const Game& g) { return g.state.turns_done; })
      .def_prop_ro("pile_taken", [](const Game& g) {
        return std::vector<int>(g.state.pile_taken.begin(), g.state.pile_taken.end());
      });
}
