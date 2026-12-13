"""Locate a yellow ring using only rendered pixels and the local crossing projector."""

import argparse
from pathlib import Path

from PIL import Image

from clausewitz.llm.spatial import locate_ring
from research.selective.learn import model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+", help="288x288 ring probe PNGs")
    args = parser.parse_args()
    policy, _ = model("projector")
    for path in args.images:
        with Image.open(path) as board:
            print(path, locate_ring(policy, board.convert("RGB")))
