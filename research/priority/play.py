"""Check forward-order replay policies in the simulator with fresh Qwen inference."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from research.intervention.skills import digest
from research.midgame.games import DRAWS, file, initialize
from research.midgame.learn import SEEDS, key
from research.midgame.play import play
from research.priority.games import OUT, PER, panel
from research.priority.learn import METHODS, checkpoint
from research.selector.features import encoder


def verify(root, method):
    path = checkpoint(root, 0)
    if read(root / "lock.json")["checkpoints"][0] != digest(path):
        raise ValueError("Wrong decision weights")
    with np.load(path, allow_pickle=False) as saved:
        bundle = encoder(), dict(saved), key("run", method, SEEDS[0], 3)
    with np.load(root / "predictions.npz", allow_pickle=False) as data:
        actions = data["actions"][0, METHODS.index(method), 0, 3]
    endings, eligible = 0, 0
    for i, t in enumerate(panel()):
        if i % PER:
            continue
        for s, row in enumerate(read(file(root, t))["rows"]):
            prefix, choice, runs = play(bundle, t, s, DRAWS["test"])
            selected = None if "early" in row else int(actions[2*i+s])
            expected = [row["early"]] if selected is None else [v[selected] for v in row["pairs"]]
            if choice != selected or prefix != row["prefix"] or expected != runs:
                raise ValueError("Unexpected live trajectory")
            endings += len(runs)
            eligible += int(choice is not None)
    print(eligible, "decisions,", endings, "endings matched")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--method", choices=METHODS, default="agreement")
    args = cli.parse_args()
    initialize()
    verify(args.root, args.method)
