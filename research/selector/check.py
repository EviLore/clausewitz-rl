"""Check the live player against a fixed sample or all precomputed branches."""

import argparse
from pathlib import Path

import torch

from clausewitz.llm.route_report import read
from research.selector.games import OPTIONS, OUT, SIZES, cases, file
from research.selector.play import load, match


def check_live(root, complete=False, replica=False):
    bundle = load(root, image_only=replica)
    split = "replica" if replica else "test"
    picks = read(root / ("replication.json" if replica else "summary.json"))["picks"]
    n = 0
    for i, t in enumerate(cases(split)):
        if not complete and i % SIZES[split]:
            continue
        data = read(file(root, t))
        for side in (0, 1):
            choice, result = match(bundle, t, side)
            idx = picks[2*i+side]
            if choice != OPTIONS[idx] or result != data["seats"][side]["runs"][idx]:
                raise ValueError(f"Live decision or game mismatch on map {i}, seat {side}")
            n += 1
        if n % 80 == 0:
            print(n, "games matched", flush=True)
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--replica", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_live(args.root, args.all, args.replica)
