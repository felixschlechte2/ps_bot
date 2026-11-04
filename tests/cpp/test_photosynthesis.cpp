#include "check.hpp"
#include "ps/state.hpp"

using namespace ps;

namespace {

// Cell reached from `c` by `steps` steps in the shadow direction of `sun`.
int step(int c, int sun, int steps) { return kBoard.shadow[sun][c][steps - 1]; }

}  // namespace

int main() {
  const RulesConfig cfg = default_config(2);
  const int center = cell_index(kBoard, 0, 0);
  const int sun = 0;

  {  // New game: pieces split between player board and available area.
    State s = new_game(cfg);
    CHECK_EQ(s.occupied, CellMask{0});
    CHECK_EQ(s.players[0].on_player_board[kSeed], 4);
    CHECK_EQ(s.players[1].available[kSmall], 4);
    CHECK(s.phase == Phase::kSetup);
  }

  {  // Unshaded trees earn their size.
    State s = new_game(cfg);
    put_piece(s, center, 0, kLarge);
    put_piece(s, cell_index(kBoard, 3, -3), 1, kSmall);
    put_piece(s, cell_index(kBoard, -3, 3), 1, kSeed);
    photosynthesis(s, cfg);
    CHECK_EQ(s.players[0].light, 3);
    CHECK_EQ(s.players[1].light, 1);
  }

  {  // Shadow blocks trees that are not taller than the caster.
    State s = new_game(cfg);
    put_piece(s, center, 0, kMedium);
    put_piece(s, step(center, sun, 1), 1, kMedium);  // shaded (2 >= 2)
    put_piece(s, step(center, sun, 2), 1, kLarge);   // taller: still earns 3
    photosynthesis(s, cfg);
    CHECK_EQ(s.players[0].light, 2);
    CHECK_EQ(s.players[1].light, 3);

    std::array<std::uint8_t, kNumCells> shadow;
    compute_shadow_heights(s, sun, shadow);
    CHECK_EQ(shadow[center], 0);
    CHECK_EQ(shadow[step(center, sun, 1)], 2);
    CHECK_EQ(shadow[step(center, sun, 2)], 2);
    CHECK_EQ(shadow[step(center, sun, 3)], 3);  // large tree's own shadow
  }

  {  // Shadow length equals tree size; a small tree's shadow ends after 1.
    State s = new_game(cfg);
    put_piece(s, center, 0, kSmall);
    put_piece(s, step(center, sun, 2), 1, kSmall);  // out of reach
    photosynthesis(s, cfg);
    CHECK_EQ(s.players[1].light, 1);
  }

  {  // Light is capped.
    State s = new_game(cfg);
    s.players[0].light = 19;
    put_piece(s, center, 0, kLarge);
    photosynthesis(s, cfg);
    CHECK_EQ(s.players[0].light, cfg.light_cap);
  }

  {  // Other sun position: shadow falls the other way.
    State s = new_game(cfg);
    put_piece(s, center, 0, kLarge);
    put_piece(s, step(center, sun, 1), 1, kSmall);
    s.sun = 3;
    photosynthesis(s, cfg);
    CHECK_EQ(s.players[1].light, 1);
  }
  return TEST_MAIN_RESULT();
}
