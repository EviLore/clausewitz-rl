"""Compare eight-pair forgetting probes selected using only the initial checkpoint."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.intervention.confirm import CONDITIONS, routes
from research.intervention.games import OUT
from research.intervention.retention import validate


def monitors(margins):
    # Within each campaign x generator there are two worlds x four prompt groups.
    # Pair member zero has option A as the correct answer in the first presentation.
    signed = (margins[..., 0] - margins[..., 1]) * np.array([.5, -.5])
    first = np.arange(8) * 8
    return dict(first=first, balanced=first + np.arange(8) % 4,
                weakest=first + signed.min(axis=-1).reshape(8, 8).argmin(axis=1))


def audit(start, end, probes):
    losses = start & ~end
    affected = losses.any(axis=1).reshape(8, 8)
    return dict(lost=int(losses.sum()), gained=int((end & ~start).sum()),
                affected_pairs=int(affected.sum()),
                uniform_expected=float(losses.sum() / 8),
                uniform_miss=float(np.prod(1. - affected.mean(axis=1))),
                detected={key: int(losses[indices].sum()) for key, indices in probes.items()})


def report(root):
    data = routes()

    def load(name):
        rows = read(root / "confirm" / f"{name}_route.json")["rows"]
        validate(rows, list(data), data)
        correct = np.array([r["choice"] == r["member"] for r in rows]).reshape(64, 2)
        margins = np.array([r["margins"] for r in rows]).reshape(64, 2, 2)
        return correct, margins

    start, margins = load("initial")
    probes = monitors(margins)
    ids = {k: np.array(list(data))[idx].tolist() for k, idx in probes.items()}
    return dict(pairs=ids, results={k: audit(start, load(k)[0], probes) for k in CONDITIONS[1:]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.root)
    path = args.root / "confirm/monitor.json"
    if args.verify:
        check(result, read(path))
    else:
        write(path, result)
    print(result["results"])
