"""Prints the weight table of heuristics per round.

    .venv/bin/python -m heuristics            # list heuristics
    .venv/bin/python -m heuristics basic      # weights of 'basic' in rounds 1..18
"""

import sys

from heuristics import HEURISTICS, print_weights

if len(sys.argv) < 2:
    print("Heuristics:", ", ".join(HEURISTICS))
else:
    for name in sys.argv[1:]:
        print_weights(name)
        print()
