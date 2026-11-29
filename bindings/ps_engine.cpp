// Python bindings for the C++ engine (module `ps_engine`).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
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
#include "ps/az.hpp"
#include <cstring>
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

  nb::bytes state_bytes() const { return nb::bytes(reinterpret_cast<const char*>(&state), sizeof(State)); }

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

// --- AlphaZero --------------------------------------------------------------

using FloatArray = nb::ndarray<float, nb::numpy, nb::c_contig, nb::device::cpu>;
using ByteArray = nb::ndarray<std::uint8_t, nb::numpy, nb::c_contig, nb::device::cpu>;

void check_rows(const FloatArray& a, std::size_t rows, std::size_t per_row, const char* name) {
  if (a.size() != rows * per_row)
    throw std::invalid_argument(std::string(name) + ": expected " + std::to_string(rows) + " x " +
                                std::to_string(per_row) + " floats, got " + std::to_string(a.size()));
}

// Numpy array that owns a std::vector.
template <typename T>
nb::ndarray<nb::numpy, T> to_numpy(std::vector<T>&& v, std::vector<std::size_t> shape) {
  auto* heap = new std::vector<T>(std::move(v));
  nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return nb::ndarray<nb::numpy, T>(heap->data(), shape.size(), shape.data(), owner);
}

struct EncodeBuffers {
  FloatArray cells, players, global, mask;
  void check(std::size_t rows) const {
    check_rows(cells, rows, kNumCells * kCellFeatures, "cells");
    check_rows(players, rows, kMaxPlayers * kPlayerFeatures, "players");
    check_rows(global, rows, kGlobalFeatures, "global");
    check_rows(mask, rows, kMaxPlayers, "mask");
  }
  void encode(std::size_t row, const State& s, const RulesConfig& cfg) {
    encode_state(s, cfg, cells.data() + row * kNumCells * kCellFeatures,
                 players.data() + row * kMaxPlayers * kPlayerFeatures,
                 global.data() + row * kGlobalFeatures, mask.data() + row * kMaxPlayers);
  }
};

AzConfig make_az_config(int simulations, double c_puct, double fpu_reduction,
                        double dirichlet_alpha_total, double dirichlet_eps, bool reuse_tree) {
  AzConfig c;
  c.simulations = simulations;
  c.c_puct = c_puct;
  c.fpu_reduction = fpu_reduction;
  c.dirichlet_alpha_total = dirichlet_alpha_total;
  c.dirichlet_eps = dirichlet_eps;
  c.reuse_tree = reuse_tree;
  return c;
}

RulesConfig rules_for(const State& s, int revolutions, bool shadow_restriction) {
  RulesConfig cfg = default_config(s.num_players);
  cfg.revolutions = revolutions;
  cfg.shadow_restriction = shadow_restriction;
  return cfg;
}

nb::dict samples_to_numpy(std::vector<TrainingSample>&& samples) {
  const std::size_t n = samples.size();
  std::vector<std::uint8_t> states(n * sizeof(State));
  std::vector<std::uint8_t> revolutions(n), restriction(n);
  std::vector<float> win(n * kMaxPlayers), score(n * kMaxPlayers), search(n * kMaxPlayers);
  std::vector<std::int64_t> offsets(n + 1, 0);
  std::vector<std::int16_t> actions;
  std::vector<float> probs;
  for (std::size_t i = 0; i < n; ++i) {
    const TrainingSample& t = samples[i];
    std::memcpy(states.data() + i * sizeof(State), &t.state, sizeof(State));
    revolutions[i] = t.revolutions;
    restriction[i] = t.shadow_restriction;
    for (int k = 0; k < kMaxPlayers; ++k) {
      win[i * kMaxPlayers + k] = t.win_share[k];
      score[i * kMaxPlayers + k] = t.score[k];
      search[i * kMaxPlayers + k] = t.search_value[k];
    }
    for (const auto& [a, p] : t.policy) {
      actions.push_back(static_cast<std::int16_t>(a));
      probs.push_back(p);
    }
    offsets[i + 1] = static_cast<std::int64_t>(actions.size());
  }
  const std::size_t m = actions.size();
  nb::dict d;
  d["states"] = to_numpy(std::move(states), {n, sizeof(State)});
  d["revolutions"] = to_numpy(std::move(revolutions), {n});
  d["shadow_restriction"] = to_numpy(std::move(restriction), {n});
  d["win_share"] = to_numpy(std::move(win), {n, static_cast<std::size_t>(kMaxPlayers)});
  d["score"] = to_numpy(std::move(score), {n, static_cast<std::size_t>(kMaxPlayers)});
  d["search_value"] = to_numpy(std::move(search), {n, static_cast<std::size_t>(kMaxPlayers)});
  d["policy_offsets"] = to_numpy(std::move(offsets), {n + 1});
  d["policy_actions"] = to_numpy(std::move(actions), {m});
  d["policy_probs"] = to_numpy(std::move(probs), {m});
  return d;
}

void bind_alphazero(nb::module_& m) {
  m.attr("CELL_FEATURES") = kCellFeatures;
  m.attr("PLAYER_FEATURES") = kPlayerFeatures;
  m.attr("GLOBAL_FEATURES") = kGlobalFeatures;
  m.attr("MAX_PLAYERS") = kMaxPlayers;
  m.attr("STATE_BYTES") = sizeof(State);

  m.def(
      "encode_states",
      [](ByteArray states, ByteArray revolutions, ByteArray restriction, FloatArray cells,
         FloatArray players, FloatArray global, FloatArray mask) {
        const std::size_t n = revolutions.size();
        if (states.size() != n * sizeof(State) || restriction.size() != n)
          throw std::invalid_argument("states / flags have inconsistent sizes");
        EncodeBuffers buf{cells, players, global, mask};
        buf.check(n);
        for (std::size_t i = 0; i < n; ++i) {
          State s;
          std::memcpy(&s, states.data() + i * sizeof(State), sizeof(State));
          buf.encode(i, s, rules_for(s, revolutions.data()[i], restriction.data()[i] != 0));
        }
      },
      "Encodes raw states (from training samples) into the given arrays.");

  m.def("to_canonical", [](int action, int rotation) { return static_cast<int>(to_canonical(static_cast<Action>(action), rotation)); });
  m.def("from_canonical", [](int action, int rotation) { return static_cast<int>(from_canonical(static_cast<Action>(action), rotation)); });

  nb::class_<SelfPlayPool>(m, "SelfPlayPool")
      .def(
          "__init__",
          [](SelfPlayPool* self, int parallel_games, std::vector<int> player_counts, int revolutions,
             bool shadow_restriction, int temperature_moves, double temperature, int leaves_per_game,
             int simulations, double c_puct, double fpu_reduction, double dirichlet_alpha_total,
             double dirichlet_eps, std::uint64_t seed, double full_search_prob, int fast_simulations) {
            for (int n : player_counts)
              if (n < kMinPlayers || n > kMaxPlayers) throw std::invalid_argument("player counts must be 2..4");
            SelfPlayConfig c;
            c.parallel_games = parallel_games;
            c.player_counts = player_counts;
            c.revolutions = revolutions;
            c.shadow_restriction = shadow_restriction;
            c.temperature_moves = temperature_moves;
            c.temperature = temperature;
            c.leaves_per_game = leaves_per_game;
            c.search = make_az_config(simulations, c_puct, fpu_reduction, dirichlet_alpha_total,
                                      dirichlet_eps, true);
            c.seed = seed;
            c.full_search_prob = full_search_prob;
            c.fast_simulations = fast_simulations;
            new (self) SelfPlayPool(c);
          },
          nb::arg("parallel_games") = 64, nb::arg("player_counts") = std::vector<int>{2},
          nb::arg("revolutions") = 3, nb::arg("shadow_restriction") = false,
          nb::arg("temperature_moves") = 30, nb::arg("temperature") = 1.0,
          nb::arg("leaves_per_game") = 1, nb::arg("simulations") = 200, nb::arg("c_puct") = 1.25,
          nb::arg("fpu_reduction") = 0.1, nb::arg("dirichlet_alpha_total") = 10.0,
          nb::arg("dirichlet_eps") = 0.25, nb::arg("seed") = 1, nb::arg("full_search_prob") = 1.0,
          nb::arg("fast_simulations") = 64)
      .def("prepare", &SelfPlayPool::prepare, nb::call_guard<nb::gil_scoped_release>())
      .def("encode_pending",
           [](const SelfPlayPool& pool, FloatArray cells, FloatArray players, FloatArray global, FloatArray mask) {
             const std::size_t rows = mask.size() / kMaxPlayers;
             EncodeBuffers{cells, players, global, mask}.check(rows);
             pool.encode_pending(cells.data(), players.data(), global.data(), mask.data());
           })
      .def("deliver",
           [](SelfPlayPool& pool, FloatArray logits, FloatArray values) {
             const std::size_t rows = values.size() / kMaxPlayers;
             check_rows(logits, rows, kNumActions, "logits");
             pool.deliver(logits.data(), values.data());
           })
      .def("take_samples", [](SelfPlayPool& pool) { return samples_to_numpy(pool.take_samples()); })
      .def("take_game_records", [](SelfPlayPool& pool) {
        // Finished games since the last call: players, winners mask, decisions,
        // full searches and final scores (player 0 started the game).
        std::vector<GameRecord> records = pool.take_game_records();
        const std::size_t n = records.size();
        std::vector<std::uint8_t> players(n), winners(n);
        std::vector<std::int32_t> decisions(n), full(n);
        std::vector<std::int16_t> scores(n * kMaxPlayers);
        for (std::size_t i = 0; i < n; ++i) {
          players[i] = records[i].num_players;
          winners[i] = records[i].winners;
          decisions[i] = records[i].decisions;
          full[i] = records[i].full_searches;
          for (int k = 0; k < kMaxPlayers; ++k) scores[i * kMaxPlayers + k] = records[i].score[k];
        }
        nb::dict d;
        d["players"] = to_numpy(std::move(players), {n});
        d["winners"] = to_numpy(std::move(winners), {n});
        d["decisions"] = to_numpy(std::move(decisions), {n});
        d["full_searches"] = to_numpy(std::move(full), {n});
        d["scores"] = to_numpy(std::move(scores), {n, static_cast<std::size_t>(kMaxPlayers)});
        return d;
      })
      .def_prop_ro("positions_evaluated", &SelfPlayPool::positions_evaluated)
      .def_prop_ro("games_finished", &SelfPlayPool::games_finished)
      .def_prop_ro("decisions", &SelfPlayPool::decisions);

  nb::class_<AzSearch>(m, "AzSearch")
      .def(
          "__init__",
          [](AzSearch* self, int simulations, double c_puct, double fpu_reduction, bool reuse_tree,
             std::uint64_t seed) {
            new (self) AzSearch(make_az_config(simulations, c_puct, fpu_reduction, 10.0, 0.25, reuse_tree), seed);
          },
          nb::arg("simulations") = 200, nb::arg("c_puct") = 1.25, nb::arg("fpu_reduction") = 0.1,
          nb::arg("reuse_tree") = true, nb::arg("seed") = 1)
      .def("set_root", [](AzSearch& s, const Game& g) { s.set_root(g.state, g.cfg); })
      .def("has_choice", &AzSearch::has_choice)
      .def("root_visits", &AzSearch::root_visits)
      .def("collect", &AzSearch::collect, nb::arg("max_leaves"), nb::arg("max_visits"))
      .def("encode_pending",
           [](const AzSearch& s, FloatArray cells, FloatArray players, FloatArray global, FloatArray mask) {
             EncodeBuffers buf{cells, players, global, mask};
             buf.check(s.num_pending());
             for (int i = 0; i < s.num_pending(); ++i) buf.encode(i, s.pending_state(i), s.rules());
           })
      .def("deliver",
           [](AzSearch& s, FloatArray logits, FloatArray values) {
             check_rows(logits, s.num_pending(), kNumActions, "logits");
             check_rows(values, s.num_pending(), kMaxPlayers, "values");
             s.deliver(logits.data(), values.data());
           })
      .def("choose", [](AzSearch& s, double temperature) { return static_cast<int>(s.choose(temperature)); },
           nb::arg("temperature") = 0.0)
      .def("win_chances", &AzSearch::win_chances)
      .def("root_children", [](const AzSearch& s) {
        nb::list out;
        for (const auto& c : s.root_children()) {
          nb::dict d;
          d["action"] = static_cast<int>(c.action);
          d["visits"] = c.visits;
          d["prior"] = c.prior;
          d["value"] = c.value;
          out.append(d);
        }
        return out;
      })
      .def_prop_ro("num_pending", &AzSearch::num_pending)
      .def_prop_ro("tree_size", &AzSearch::tree_size);
}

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
      .def("state_bytes", &Game::state_bytes)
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

  bind_alphazero(m);
}
