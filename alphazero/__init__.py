"""AlphaZero for Photosynthesis: network, self-play, training. See docs/ALPHAZERO.md."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("PS_BUILD_DIR", os.path.join(ROOT, "build")))
