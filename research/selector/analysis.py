"""Locked reward evaluation with paired map bootstrap and exact image-swap controls."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.selector.games import OPTIONS, OUT, SITES, SIZES
from research.selector.learn import KINDS, ORDERS, SEEDS, inputs, lock_training

ACTIONS = len(OPTIONS)
REPEATS = 20000


def selected(q, action):
    return np.take_along_axis(q, action[..., None], axis=-1)[..., 0]


def predictions(models, x):
    predictions = {}
    for name, stages in models.items():
        method = name.split("_")[1]
        features = x[method if method in KINDS else "visual"]
        predictions[name] = np.stack([(features @ w).argmax(axis=1) for w in stages])
    return predictions


def matrix(q, sets, order):
    """One row per checkpoint, one column per campaign in canonical order."""
    rewards = np.stack([np.stack([selected(q, a) for a in s]) for s in sets])
    stages = rewards.reshape(len(sets), 4, 4, -1).mean(axis=-1)
    acquisition = np.array([stages[:, -1, c]-stages[:, j, c]
                            for j, c in enumerate(order[:-1])])
    return dict(scores=stages.mean(axis=0).tolist(),
                change=float(acquisition.mean()), per_seed=acquisition.mean(axis=0).tolist(),
                final=stages[:, -1].mean(axis=1).tolist())


def other_scores(q, picks, width):
    """Average other maps' actions within each group, preserving seats."""
    r = q.reshape(-1, width, 2, ACTIONS)
    a = picks.reshape(-1, width, 2)
    counts = np.eye(ACTIONS)[a].sum(axis=1, keepdims=True)
    return (((counts*r).sum(axis=-1)-selected(r, a))/(width-1)).ravel()


def resamples(count, seed=2026, n=SIZES["test"]):
    """Resample maps, never seats. Each draw is represented by its multiplicities."""
    rng = np.random.default_rng(seed)
    strata = 4*len(SITES)
    for start in range(0, count, 250):
        size = min(count-start, 250)
        ids = rng.integers(n, size=(size, strata, n)).reshape(-1, n)
        offset = n*np.arange(len(ids))[:, None]
        yield np.bincount((ids+offset).ravel(), minlength=ids.size).reshape(size, -1)


def swap_mean(q, picks, weights, width):
    # Recompute the exact off-diagonal expectation for each bootstrap sample.
    # Exclude each slot itself, including when a map occurs more than once.
    w = weights.reshape(len(weights), -1, width)
    a = np.eye(ACTIONS)[picks].reshape(-1, width, 2*ACTIONS)
    r = q.reshape(-1, width, 2*ACTIONS)
    actions = np.einsum("bgm,gmd->bgd", w, a)
    returns = np.einsum("bgm,gmd->bgd", w, r)
    same = weights @ selected(q, picks).reshape(-1, 2).sum(axis=1)
    return ((actions*returns).sum(axis=(1, 2))-same)/((width-1)*len(q))


def interval(point, sample):
    return [float(point), *np.percentile(sample, [2.5, 97.5]).tolist()]


def bootstrap(q, scores, picks, count=REPEATS, primary="visual"):
    n = len(q)//(8*len(SITES))
    widths = {"swap": len(q)//8, "local": n}
    raw = dict(scores)
    for name, width in widths.items():
        raw[name] = other_scores(q, picks, width)
    values = np.stack([v.reshape(-1, 2).mean(axis=1) for v in scores.values()], axis=1)
    chunks = []
    for w in resamples(count, n=n):
        means = w @ values / len(values)
        chunks.append(np.column_stack([means, *[swap_mean(q, picks, w, width)
                                                for width in widths.values()]]))
    samples = dict(zip(raw, np.concatenate(chunks).T, strict=True))
    points = {k: v.mean() for k, v in raw.items()}
    levels = {k: interval(points[k], samples[k]) for k in raw}
    differences = {k: interval(points[primary]-points[k], samples[primary]-samples[k])
                   for k in raw if k != primary}
    return levels, differences


def report(root, count=REPEATS, replica=False):
    cfg, models = lock_training(root, verify=True)
    primary = "image" if replica else "visual"
    x, q, images = inputs(root, "replica" if replica else "test")
    for prior in (("train", "test") if replica else ("train",)):
        if set(images) & set(read(root / f"features/{prior}.json")["images"]):
            raise ValueError(f"A view from {prior} reappeared in the evaluation sample")
    choices = predictions(models, x)
    results, continual = {}, {}
    for way, order in ORDERS.items():
        continual[way] = {}
        for name in (*KINDS, "latest", "replay", "pg"):
            key = f"{way}_{name}"
            group = ([choices[f"{key}_{s}"] for s in SEEDS] if name in ("replay", "pg")
                     else [choices[key]])
            continual[way][name] = matrix(q, group, order)
            if way == "forward":
                results[name] = np.mean([selected(q, s[-1]) for s in group], axis=0)
    for i, name in enumerate(OPTIONS):
        results[name] = q[:, i]
    results["fixed"] = q[:, cfg["fixed"]]
    picks = choices[f"forward_{primary}"][-1]
    levels, effects = bootstrap(q, results, picks, count, primary)
    score = results[primary]
    changed = score-results["defer"]
    details = dict(wins=int((score == 1).sum()),
                   losses=int((score == 0).sum()),
                   draws=int((score == .5).sum()),
                   gains=int((changed > 0).sum()), regressions=int((changed < 0).sum()),
                   action_counts=np.bincount(picks, minlength=ACTIONS).tolist(),
                   blind_changes=int((picks != choices["forward_blind"][-1]).sum()),
                   by_seat=score.reshape(-1, 2).mean(axis=0).tolist(),
                   by_site=score.reshape(4, len(SITES), -1).mean(axis=(0, 2)).tolist())
    return dict(levels=levels, effects=effects, continual=continual, details=details,
                picks=picks.tolist(), fixed=cfg["fixed"], repeats=count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replica", action="store_true")
    args = parser.parse_args()
    summary = report(args.root, replica=args.replica)
    path = args.root / ("replication.json" if args.replica else "summary.json")
    if args.verify:
        check(summary, read(path))
    else:
        write(path, summary)
    print(summary["levels"])
    print(summary["details"])
