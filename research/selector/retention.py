"""Exploratory paired uncertainty for retention across the two evaluation panels."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.selector.analysis import REPEATS, interval, predictions, resamples, selected
from research.selector.games import OUT, SIZES
from research.selector.learn import ORDERS, SEEDS, inputs

METHODS = ("visual", "image", "replay", "pg", "latest")


def retention(scores, order):
    """Return per-map change since acquisition, zeroing the last task with 4/3 scaling."""
    groups = scores.reshape(4, 4, -1, 2).mean(axis=-1)
    change = np.zeros_like(groups[-1])
    for stage, c in enumerate(order[:-1]):
        change[c] = groups[-1, c] - groups[stage, c]
    return (4/3)*change.ravel()


def compare(root, split, count=REPEATS):
    x, q, _ = inputs(root, split)
    with np.load(root / "policies.npz", allow_pickle=False) as models:
        choices = predictions(models, x)
    summary = read(root / ("summary.json" if split == "test" else "replication.json"))
    contrasts = {}
    for way, order in ORDERS.items():
        changes = {}
        for method in METHODS:
            name = f"{way}_{method}"
            keys = [f"{name}_{s}" for s in SEEDS] if method in ("replay", "pg") else [name]
            rewards = np.mean([[selected(q, a) for a in choices[key]] for key in keys], axis=0)
            changes[method] = retention(rewards, order)
            np.testing.assert_allclose(changes[method].mean(),
                                       summary["continual"][way][method]["change"], atol=1e-12)
        for key, value in changes.items():
            contrasts[way, key, "change"] = value
            if key in ("visual", "replay", "pg"):
                contrasts[way, key, "vs_latest"] = value-changes["latest"]
    values = np.stack(list(contrasts.values()), axis=1)
    dist = np.concatenate([w @ values / len(values) for w in resamples(count, n=SIZES[split])])
    result = {way: {key: {} for key in METHODS} for way in ORDERS}
    for j, (way, key, metric) in enumerate(contrasts):
        result[way][key][metric] = interval(values[:, j].mean(), dist[:, j])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = {split: compare(args.root, split) for split in ("test", "replica")}
    path = args.root / "retention.json"
    if args.verify:
        check(result, read(path))
    else:
        write(path, result)
