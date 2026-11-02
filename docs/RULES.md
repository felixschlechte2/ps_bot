# Photosynthesis — rules specification

This file is the single source of truth for the engine. It follows the official
rulebook (Blue Orange, UK edition:
https://blueorangegames.eu/wp-content/uploads/2019/01/PHOTOSYNTHESIS_rules_UK.pdf).
Values the rulebook does not print (they only appear on the physical components)
are marked **[ASSUMPTION]** and still need to be checked against a real copy of
the game. All of them live in `RulesConfig` (`engine/include/ps/config.hpp`).

## 1. Board

- 37 hexagonal spaces forming a hexagon of radius 3.
- Coordinates: axial `(q, r)` with `s = -q - r`; a space exists iff
  `max(|q|, |r|, |s|) <= 3`. Distance between two spaces is the hex distance
  `max(|dq|, |dr|, |ds|)`.
- Soil richness depends on the distance `d` from the center:

  | Ring (d) | Spaces | Leaves |
  |---|---|---|
  | 0 (center) | 1 | 4 |
  | 1 | 6 | 3 |
  | 2 | 12 | 2 |
  | 3 (edge) | 18 | 1 |

## 2. Pieces

Per player: 6 seeds, 8 small, 4 medium, 2 large trees.
Sizes: seed = 0, small = 1, medium = 2, large = 3.

Each piece is in exactly one of four places:
- **player board** (must be bought before use),
- **available area** (can be planted / used for growing),
- **main board**,
- **box** (removed from the game; happens when a returned piece finds no free
  space on the player board).

Starting distribution per player:

| Kind | Player board (capacity) | Available | Total |
|---|---|---|---|
| Seed | 4 | 2 | 6 |
| Small | 4 | 4 (2 of them are placed during setup) | 8 |
| Medium | 3 | 1 | 4 |
| Large | 2 | 0 | 2 |

Player board prices, listed from cheapest (bottom) to most expensive (top)
**[ASSUMPTION]**:

| Kind | Prices |
|---|---|
| Seed | 1, 1, 2, 2 |
| Small | 2, 2, 3, 3 |
| Medium | 3, 3, 4 |
| Large | 4, 5 |

Buying always takes the cheapest piece still on the board; returning a piece
puts it on the cheapest *empty* space directly below the occupied ones (the
"topmost available space"). Therefore the occupied spaces of a column are always
the `n` most expensive ones, and a column is fully described by its count `n`:
the next purchase costs `prices[capacity - n]`.

## 3. Light points

- Each player has a light point track starting at 0.
- Maximum 20 light points; any excess is lost **[ASSUMPTION]**.

## 4. Setup

1. Player 0 is the first player (holds the First Player Token).
2. In player order starting with player 0, each player places one small tree
   from their available area on an empty edge space (ring 3). Then a second
   round in the same order. No light points are paid.
3. The sun starts at position 0.

## 5. Sun and shadows

- The sun has 6 positions `0..5`, advancing by one (clockwise) per round.
- Shadows are cast in the direction pointing away from the sun. For sun position
  `p` the shadow direction is the axial direction vector `DIRS[p]`
  (the exact orientation is irrelevant for play strength by symmetry).
- A tree of size `h` (1–3) shades the next `h` spaces in the shadow direction.
  Seeds cast no shadow. A space's **shadow height** is the maximum size of all
  trees shading it (0 if none). Trees in shadow still cast their own shadow.
- A tree of size `h` on a space with shadow height `s` is **in shadow** iff
  `s >= h`.

## 6. Rounds

- A normal game has 3 revolutions × 6 positions = **18 rounds**
  (advanced variant: 4 revolutions = 24 rounds).
- Each round:
  1. **Photosynthesis phase**: the sun moves to the next position (not in the
     first round). Every tree not in shadow earns its owner light points equal
     to its size.
  2. **Life cycle phase**: starting with the first player and going in player
     order, each player takes one turn consisting of any number of actions
     (each paid with light points), ended by an explicit "end turn".
  3. The First Player Token passes to the next player.
- After the last round the game ends.

## 7. Actions (life cycle phase)

**Space lock:** during one turn, a player may perform at most one action that
involves a given space. Every action that involves a space locks it until the
end of that turn. Planting involves two spaces (source tree and target), both
get locked **[ASSUMPTION: any action locks its spaces]**. Consequences:
- a tree can plant at most one seed per turn,
- a tree cannot grow and then plant (or plant and then grow),
- a seed planted this turn cannot grow this turn,
- a space emptied by harvesting cannot be planted on this turn.

| Action | Cost | Conditions | Effect |
|---|---|---|---|
| **Buy** (kind k) | price of the cheapest piece of k on the player board | at least one piece of k on the player board | piece moves to available area. Involves no space. |
| **Plant** (src → dst) | 1 | own tree (size ≥ 1) on `src`; `dst` empty **[ASSUMPTION]**; `1 <= dist(src, dst) <= size(src)` (pieces in between do not matter **[ASSUMPTION]**); a seed in the available area; `src`, `dst` not locked | seed from available area placed on `dst` |
| **Grow** (space) | seed→small 1, small→medium 2, medium→large 3 | own piece of size < 3 on the space; next size in the available area; space not locked | piece replaced by next size; old piece returns to the player board (or the box if its column is full) |
| **Harvest** (space) | 4 | own large tree on the space; space not locked | tree returns to the player board (or the box); player takes the top scoring token of the pile matching the space's leaves |

### Scoring tokens

Piles by leaves, top to bottom **[ASSUMPTION]**:

| Leaves | Tokens |
|---|---|
| 4 | 22, 21, 20 |
| 3 | 19, 18, 18, 17, 17 |
| 2 | 17, 16, 16, 14, 14, 13, 13 |
| 1 | 14, 14, 13, 13, 13, 12, 12, 12, 12 |

- If the matching pile is empty, take the top token of the next pile with fewer
  leaves, and so on. If all of those are empty, the harvest still happens but
  yields no token **[ASSUMPTION]**.
- **2 players:** the 4-leaf pile is not used (it starts empty), so harvesting
  in the center takes from the 3-leaf pile — this follows from the rule above.

## 8. End of game

- Score = sum of scoring tokens + `floor(light points / 3)`.
- Highest score wins. Tie-break: most seeds and trees on the main board. If still
  tied, the tied players share the win.

## 9. Advanced variant (optional, configurable)

- **4th revolution**: 24 rounds instead of 18.
- **Shadow restriction**: a player cannot plant a seed on, or grow a piece on, a
  space that is shadowed. With the current sun position, a seed (size 0) counts
  as shadowed if the shadow height is ≥ 1; a tree of size `h` if the shadow
  height is ≥ `h` **[ASSUMPTION: same definition as for light]**.
