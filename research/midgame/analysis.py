"""Paired-map inference for game score, drift and continual retention."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.midgame.games import OUT, SIZES
from research.midgame.learn import (METHODS, THRESHOLD, dataset, key, predict,
                                     training_hash, weights)
from research.selector.analysis import REPEATS, interval, resamples
from research.selector.learn import ORDERS, SEEDS
from research.selector.retention import retention


def reliability(scores, legal):
    """Check whether switching on an apparent gain transfers to fresh draws."""
    a, b = np.split(scores[legal, :, 1]-scores[legal, :, 0], 2, axis=1)
    a, b = a.mean(axis=1), b.mean(axis=1)
    chosen = a > 0
    decisive = (a != 0) & (b != 0)
    return dict(eligible=len(a), early=int((~legal).sum()), switches=int(chosen.sum()),
                apparent=float((chosen*a).mean()), independent=float((chosen*b).mean()),
                decisive=int(decisive.sum()), same=int((a*b > 0).sum()),
                flipped=int((a*b < 0).sum()), tied=int((b[chosen] == 0).sum()))


def decisions(models, way, method, x, legal):
    return np.stack([[legal & (predict(models, key(way, method, seed, i), x) > THRESHOLD)
                      for i in range(4)] for seed in SEEDS])


def per_map(a):
    return a.reshape(-1, 2).mean(axis=1)


def flips(picks, order):
    """Fraction of seeds that changed action since acquisition for that campaign."""
    groups = picks.reshape(len(picks), 4, 4, -1)
    return np.stack([(groups[:, -1, c] != groups[:, j, c]).mean(axis=0)
                     for j, c in enumerate(order[:-1])])


def drift_samples(w, legal, order, changes):
    """Weight campaigns equally and recompute each eligible denominator per draw."""
    tasks = list(order[:-1])
    mask = legal.reshape(4, -1)[tasks]
    counts = w.reshape(len(w), 4, -1)[:, tasks]
    total = np.einsum("bti,ti->bt", counts, mask.reshape(3, -1, 2).sum(axis=2))
    numerator = (np.stack(changes)*mask).reshape(len(changes), 3, -1, 2).sum(axis=3)
    totals = np.einsum("bti,mti->btm", counts, numerator)
    return (totals/total[:, :, None]).mean(axis=1)


def measure(picks, q, legal, order):
    """Average five separately deployed policies. Never threshold their mean."""
    returns = q[:, 0]+picks*(q[:, 1]-q[:, 0])
    pooled = returns.mean(axis=0)
    matrix = pooled.reshape(4, 4, -1).mean(axis=2)
    changed = []
    better = worse = tied = 0
    for j, c in enumerate(order[:-1]):
        idx = (np.arange(len(q))//(len(q)//4) == c) & legal
        switched = picks[:, j, idx] != picks[:, -1, idx]
        delta = (returns[:, -1, idx]-returns[:, j, idx])[switched]
        better += int((delta > 0).sum())
        worse += int((delta < 0).sum())
        tied += int((delta == 0).sum())
        changed.append(float(switched.mean()))
    acquired = [matrix[j, c] for j, c in enumerate(order)]
    metrics = dict(scores=matrix.tolist(), acquired=float(np.mean(acquired[:3])),
                   drift=float(np.mean(changed)), switches=float(picks[:, -1, legal].mean()),
                   changes=dict(better=better, worse=worse, tied=tied),
                   seeds=returns[:, -1].mean(axis=1).tolist())
    return metrics, per_map(pooled[-1]), retention(pooled, order)


def swap_gain(w, legal, prob, advantage, width):
    """Mean actual minus other-board score per resample. Omit early rows as donors."""
    # Per group: sum(p*d) - (sum(p)*sum(d) - sum(p*d))/(count - 1).
    # Resampled copies occupy different donor slots, as for a shuffled bootstrap sample.
    values = np.stack([legal, prob*legal, advantage*legal, prob*advantage*legal], axis=-1)
    cells = values.reshape(-1, width, 2, 4)
    totals = np.einsum("bgi,gisk->bgsk", w.reshape(len(w), -1, width), cells)
    n, p, d, pd = np.moveaxis(totals, -1, 0)
    gain = (n*pd - p*d)/np.maximum(1., n-1)
    return np.where(n > 1, gain, 0).sum(axis=(1, 2))/len(legal)


def estimate(values, legal, prob, advantage, repeats, order, changes):
    width = SIZES["test"]
    table = np.column_stack(list(values.values()))

    def calculate(w):
        means = w @ table / len(table)
        return np.column_stack([means, swap_gain(w, legal, prob, advantage, width),
                                drift_samples(w, legal, order, list(changes.values()))])

    points = calculate(np.ones((1, len(table))))[0]
    samples = np.concatenate([calculate(w) for w in resamples(repeats, n=width)])
    return {k: interval(points[j], samples[:, j])
            for j, k in enumerate([*values, "anchor_minus_swap", *changes])}


def report(root, repeats=REPEATS):
    train, r, seen, train_images = dataset(root, "train")
    if read(root / "lock.json")["training"] != training_hash(train, r, seen):
        raise ValueError("Unexpected training data")
    models = weights(root)
    x, scores, legal, images = dataset(root, "test")
    if (set(train_images) & set(images)) - {None}:
        raise ValueError("Repeated view across training and evaluation")
    q = scores.mean(axis=1)
    results = {}
    for way, order in ORDERS.items():
        stages, values, changes = {}, {}, {}
        for method in METHODS:
            picks = decisions(models, way, method, x, legal)
            metrics, final, change = measure(picks, q, legal, order)
            stages[method] = metrics
            changes[method+"_drift"] = flips(picks, order)
            values[method] = final
            values[method+"_retention"] = change
            if method == "anchor":
                prob = picks[:, -1].mean(axis=0)
        values["center"] = per_map(q[:, 0])
        values["greedy"] = per_map(q[:, 1])
        for name in ("sequential", "replay", "blind", "joint"):
            values["retention_vs_"+name] = values["anchor_retention"]-values[name+"_retention"]
            changes["drift_vs_"+name] = changes["anchor_drift"]-changes[name+"_drift"]
        for name in ("sequential", "replay", "blind", "joint", "center", "greedy"):
            values["anchor_minus_"+name] = values["anchor"]-values[name]
        estimates = estimate(values, legal, prob, q[:, 1]-q[:, 0], repeats, order, changes)
        for method in METHODS:
            np.testing.assert_allclose(estimates[method+"_drift"][0], stages[method]["drift"])
        results[way] = dict(methods=stages, estimates=estimates)
    return dict(orders=results, repeats=repeats, train=reliability(r, seen),
                test=reliability(scores, legal))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    summary = report(args.root)
    path = args.root / "summary.json"
    if args.verify:
        check(summary, read(path))
    else:
        write(path, summary)
    print(summary["train"], summary["test"])
    print(summary["orders"]["forward"]["estimates"])
