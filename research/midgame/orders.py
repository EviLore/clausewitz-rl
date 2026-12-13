"""Exploratory sensitivity to all 24 curricula using the original frozen dataset."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.midgame.analysis import measure
from research.midgame.games import OUT, initialize
from research.midgame.learn import THRESHOLD, dataset, predict, stream, training_hash
from research.selector.learn import ORDERS, SEEDS

METHODS = ("anchor", "replay", "sequential")
DEST = Path(__file__).with_name("orders.json")


def run_order(job):
    """Refit with the original budgets. Only training data enter each update."""
    x, target, train_ok, test, q, test_ok, order = job
    report = {}
    for method in METHODS:
        actions = []
        for seed in SEEDS:
            checkpoints = stream(x, target, train_ok, order, method, seed)
            decisions = []
            for state in checkpoints:
                model = {"model/"+k: v for k, v in state.items()}
                decisions.append(test_ok & (predict(model, "model", test) > THRESHOLD))
            actions.append(decisions)
        stats, final, change = measure(np.array(actions), q, test_ok, order)
        report[method] = dict(drift=stats["drift"], retention=float(change.mean()),
                              score=float(final.mean()), acquisition=stats["acquired"])
    return dict(order=list(order), methods=report)


def validate(rows, summary):
    if [tuple(row["order"]) for row in rows] != list(permutations(range(4))):
        raise ValueError("Missing or duplicated curriculum")
    for way, ref in ORDERS.items():
        expected = summary["orders"][way]
        actual = next(r["methods"] for r in rows if tuple(r["order"]) == ref)
        for m in METHODS:
            stage = expected["methods"][m]
            values = expected["estimates"]
            check(actual[m], dict(drift=stage["drift"], retention=values[m+"_retention"][0],
                                  score=values[m][0], acquisition=stage["acquired"]))


def sweep(root, workers):
    train, scores, train_ok, _ = dataset(root, "train")
    if read(root / "lock.json")["training"] != training_hash(train, scores, train_ok):
        raise ValueError("Unexpected training data")
    targets = (scores[:, :, 1]-scores[:, :, 0]).mean(axis=1)
    x, returns, test_ok, _ = dataset(root, "test")
    data = (train, targets, train_ok, x, returns.mean(axis=1), test_ok)
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        rows = []
        for row in pool.map(run_order, [(*data, order) for order in permutations(range(4))]):
            rows.append(row)
            print(len(rows), "of 24 orders", flush=True)
    validate(rows, read(root / "summary.json"))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--output", type=Path, default=DEST)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    result = sweep(args.root, args.workers)
    if args.verify:
        check(result, read(args.output))
    else:
        write(args.output, result)
    for base in ("sequential", "replay"):
        for metric in ("drift", "retention", "score"):
            diffs = np.array([r["methods"]["anchor"][metric]-r["methods"][base][metric]
                              for r in result])
            print(base, metric, "positive", sum(diffs > 1e-10), "negative", sum(diffs < -1e-10),
                  "min/mean/max", 100*np.array([diffs.min(), diffs.mean(), diffs.max()]))
