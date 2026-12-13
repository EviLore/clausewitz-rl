"""All-subset selection audit and a secondary action-value regression diagnostic."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check, interval, returns
from research.intervention.games import OUT
from research.intervention.learn import features, outcomes

PENALTIES = (.001, .01, .1, 1., 10.)


def selection(scores, budget, fixed):
    """Average tied winners and then all splits inside each independent world."""
    worlds, n, actions = scores.shape
    if not 0 < budget < n:
        raise ValueError("Both sides of the split must be nonempty")
    splits = np.array(list(combinations(range(n), budget)))
    weights = np.zeros((len(splits), n))
    weights[np.arange(len(splits))[:, None], splits] = 1.
    chosen = (weights @ scores.transpose(1, 0, 2).reshape(n, -1)).reshape(-1, worlds, actions)
    remaining = scores.sum(axis=1) - chosen
    winner = chosen == chosen.max(axis=-1, keepdims=True)
    def gain(total, size):
        advantage = (total * winner).sum(axis=-1) / winner.sum(axis=-1) - total[:, :, fixed]
        return advantage.mean(axis=0) / size

    return gain(chosen, budget), gain(remaining, n-budget), len(splits)


def ridge(x, y, z, penalty):
    """Dual form keeps the solve small relative to Qwen's feature dimension."""
    return (z @ x.T) @ np.linalg.solve(x @ x.T + penalty*np.eye(len(x)), y)


def validate(x, y):
    errors = []
    for penalty in PENALTIES:
        pred = np.zeros_like(y)
        for f in range(4):
            hold = np.arange(len(y)) % 4 == f
            pred[hold] = ridge(x[~hold], y[~hold], x[hold], penalty)
        errors.append(float(np.mean((pred-y)**2)))
    return errors


def regression(x, y, z, test, fixed):
    errors = validate(x, y)
    selected = int(np.argmin(errors))
    data = []
    swap = np.arange(len(test)) ^ 1
    for penalty, mse in zip(PENALTIES, errors, strict=True):
        picks = ridge(x, y, z, penalty).argmax(axis=1)
        a, b = returns(test, picks), returns(test, picks[swap])
        data.append(dict(penalty=penalty, validation_error=mse,
                         changed=float((picks != picks[swap]).mean()), score=interval(a),
                         vs_fixed=interval(a - test[:, fixed]), vs_swap=interval(a - b)))
    return dict(selected=selected, grid=data)


def report(root):
    scores, _ = outcomes(root, "test")
    fixed = read(root / "lock.json")["fixed"]
    curve = []
    for k in range(1, 9):
        a, b, n = selection(scores, k, fixed)
        curve.append(dict(budget=k, subsets=n, apparent=interval(a), fresh=interval(b),
                          optimism=interval(a-b)))
    train, test = [features(root, split) for split in ("train", "test")]
    q = outcomes(root, "train")[0].mean(axis=1)
    y = q - q.mean(axis=1, keepdims=True)
    models = {key: regression(train[key], y, test[key], scores.mean(axis=1), fixed)
              for key in train}
    return dict(curve=curve, ridge=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.root)
    file = args.root / "diagnostic.json"
    if args.verify:
        check(result, read(file))
    else:
        write(file, result)
    for row in result["curve"]:
        print(row["budget"], row["apparent"][0], row["fresh"][0])
    for name, model in result["ridge"].items():
        print(name, model["grid"][model["selected"]])
