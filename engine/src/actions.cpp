#include "ps/actions.hpp"

#include <bit>
#include <cassert>

namespace ps {

namespace {

constexpr CellMask bit(int cell) { return CellMask{1} << cell; }

bool is_shadowed(const std::array<std::uint8_t, kNumCells>& shadow, int cell, int size) {
  return shadow[cell] >= (size < 1 ? 1 : size);
}

void return_piece(PlayerState& p, const RulesConfig& cfg, int size) {
  if (p.on_player_board[size] < cfg.column_capacity[size]) ++p.on_player_board[size];
}

int take_token(State& s, const RulesConfig& cfg, int cell) {
  for (int pile = kBoard.leaves[cell] - 1; pile >= 0; --pile) {
    if (s.pile_taken[pile] < cfg.pile_size[pile]) return cfg.piles[pile][s.pile_taken[pile]++];
  }
  return cfg.empty_pile_bonus;
}

void next_turn(State& s, const RulesConfig& cfg) {
  s.locked = 0;
  ++s.turns_done;
  s.current_player = static_cast<std::uint8_t>((s.current_player + 1) % s.num_players);
  if (s.turns_done < s.num_players) return;
  s.turns_done = 0;
  s.first_player = static_cast<std::uint8_t>((s.first_player + 1) % s.num_players);
  s.current_player = s.first_player;
  ++s.round;
  if (s.round == cfg.num_rounds()) {
    s.phase = Phase::kGameOver;
    return;
  }
  s.sun = static_cast<std::uint8_t>((s.sun + 1) % kNumSunPositions);
  photosynthesis(s, cfg);
}

}  // namespace

int buy_price(const State& s, const RulesConfig& cfg, int player, int size) {
  const int n = s.players[player].on_player_board[size];
  return cfg.prices[size][cfg.column_capacity[size] - n];
}

void legal_actions(const State& s, const RulesConfig& cfg, ActionList& out) {
  out.size = 0;
  if (s.phase == Phase::kGameOver) return;
  if (s.phase == Phase::kSetup) {
    for (CellMask m = kBoard.edge_mask & ~s.occupied; m; m &= m - 1)
      out.push(setup_action(std::countr_zero(m)));
    return;
  }

  const int me = s.current_player;
  const PlayerState& p = s.players[me];
  std::array<std::uint8_t, kNumCells> shadow;
  if (cfg.shadow_restriction) compute_shadow_heights(s, s.sun, shadow);

  for (int k = 0; k < kNumSizes; ++k)
    if (p.on_player_board[k] > 0 && buy_price(s, cfg, me, k) <= p.light)
      out.push(buy_action(k));

  const bool can_plant = p.available[kSeed] > 0 && p.light >= cfg.plant_cost;
  const CellMask free = ~s.occupied & ~s.locked & kBoard.all_mask;
  for (int c = 0; c < kNumCells; ++c) {
    const std::uint8_t piece = s.cells[c];
    if (piece == kEmptyCell || piece_owner(piece) != me || (s.locked & bit(c))) continue;
    const int size = piece_size(piece);
    if (can_plant && size >= kSmall) {
      for (CellMask m = kBoard.seed_range[size][c] & free; m; m &= m - 1) {
        const int dst = std::countr_zero(m);
        if (cfg.shadow_restriction && is_shadowed(shadow, dst, kSeed)) continue;
        out.push(plant_action(c, dst));
      }
    }
    if (size < kLarge && p.available[size + 1] > 0 && p.light >= cfg.grow_cost[size] &&
        !(cfg.shadow_restriction && is_shadowed(shadow, c, size)))
      out.push(grow_action(c));
    if (size == kLarge && p.light >= cfg.harvest_cost) out.push(harvest_action(c));
  }
  out.push(kEndTurn);
}

void apply_action(State& s, const RulesConfig& cfg, Action a) {
  const int me = s.current_player;
  PlayerState& p = s.players[me];

  if (a == kEndTurn) {
    next_turn(s, cfg);
  } else if (a < kSetupBase) {
    const int size = a - kBuyBase;
    p.light = static_cast<std::uint8_t>(p.light - buy_price(s, cfg, me, size));
    --p.on_player_board[size];
    ++p.available[size];
  } else if (a < kGrowBase) {
    const int cell = a - kSetupBase;
    put_piece(s, cell, me, kSmall);
    --p.available[kSmall];
    ++s.turns_done;
    s.current_player = static_cast<std::uint8_t>((s.current_player + 1) % s.num_players);
    if (s.turns_done == cfg.setup_trees_per_player * s.num_players) {
      s.phase = Phase::kLifeCycle;
      s.turns_done = 0;
      s.current_player = s.first_player;
      photosynthesis(s, cfg);  // first round: the sun does not move
    }
  } else if (a < kHarvestBase) {
    const int cell = a - kGrowBase;
    const int size = piece_size(s.cells[cell]);
    p.light = static_cast<std::uint8_t>(p.light - cfg.grow_cost[size]);
    --p.available[size + 1];
    return_piece(p, cfg, size);
    s.cells[cell] = encode_piece(me, size + 1);
    s.locked |= bit(cell);
  } else if (a < kPlantBase) {
    const int cell = a - kHarvestBase;
    p.light = static_cast<std::uint8_t>(p.light - cfg.harvest_cost);
    remove_piece(s, cell);
    return_piece(p, cfg, kLarge);
    p.score = static_cast<std::uint16_t>(p.score + take_token(s, cfg, cell));
    s.locked |= bit(cell);
  } else {
    const int src = (a - kPlantBase) / kNumCells;
    const int dst = (a - kPlantBase) % kNumCells;
    p.light = static_cast<std::uint8_t>(p.light - cfg.plant_cost);
    --p.available[kSeed];
    put_piece(s, dst, me, kSeed);
    s.locked |= bit(src) | bit(dst);
  }
  assert(check_invariants(s, cfg) == nullptr);
}

const char* check_invariants(const State& s, const RulesConfig& cfg) {
  if (s.num_players != cfg.num_players) return "num_players mismatch";
  if (s.current_player >= s.num_players || s.first_player >= s.num_players)
    return "player index out of range";
  if (s.round > cfg.num_rounds()) return "round out of range";
  if (s.sun >= kNumSunPositions) return "sun out of range";
  if ((s.occupied | s.locked) & ~kBoard.all_mask) return "mask outside board";

  std::array<std::array<int, kNumSizes>, kMaxPlayers> on_board{};
  for (int c = 0; c < kNumCells; ++c) {
    const bool occupied = s.occupied >> c & 1;
    if (occupied != (s.cells[c] != kEmptyCell)) return "occupied mask mismatch";
    if (!occupied) continue;
    if (piece_owner(s.cells[c]) >= s.num_players) return "piece owner out of range";
    ++on_board[piece_owner(s.cells[c])][piece_size(s.cells[c])];
  }

  for (int p = 0; p < s.num_players; ++p) {
    const PlayerState& ps = s.players[p];
    if (ps.light > cfg.light_cap) return "light above cap";
    for (int k = 0; k < kNumSizes; ++k) {
      if (ps.on_player_board[k] > cfg.column_capacity[k]) return "column over capacity";
      // Pieces can only leave the game (to the box), never appear.
      const int total = cfg.column_capacity[k] + cfg.initial_available[k];
      if (ps.on_player_board[k] + ps.available[k] + on_board[p][k] > total)
        return "too many pieces";
    }
  }
  for (int i = 0; i < kNumLeafTypes; ++i)
    if (s.pile_taken[i] > cfg.pile_size[i]) return "pile overdrawn";
  if (s.phase == Phase::kGameOver && s.locked) return "locked spaces after game end";
  return nullptr;
}

int final_score(const State& s, const RulesConfig& cfg, int player) {
  const PlayerState& p = s.players[player];
  const int light_points = p.light == 0 ? 0 : p.light / cfg.light_track_row_length + 1;
  return p.score + light_points;
}

int pieces_on_board(const State& s, int player) {
  int n = 0;
  for (CellMask m = s.occupied; m; m &= m - 1)
    n += piece_owner(s.cells[std::countr_zero(m)]) == player;
  return n;
}

int winners_mask(const State& s, const RulesConfig& cfg) {
  int best_score = -1;
  int best_pieces = -1;
  int mask = 0;
  for (int p = 0; p < s.num_players; ++p) {
    const int score = final_score(s, cfg, p);
    const int pieces = pieces_on_board(s, p);
    if (score > best_score || (score == best_score && pieces > best_pieces)) {
      best_score = score;
      best_pieces = pieces;
      mask = 0;
    }
    if (score == best_score && pieces == best_pieces) mask |= 1 << p;
  }
  return mask;
}

}  // namespace ps
