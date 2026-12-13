"""Exploratory checks of the stochastic training policy and within-prompt ranking."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.midgame.analysis import per_map, swap_gain
from research.qwenrl.analysis import positions, read_cells
from research.qwenrl.board import OUT, PREVIOUS, rewards
from research.qwenrl.games import PER
from research.qwenrl.learn import TEMP, verify
from research.selector.analysis import REPEATS, interval, resamples


def pairs(advantage, width):
    """Each pair shares a prompt, seat and site but has opposing empirical winners."""
    ids = np.arange(len(advantage)).reshape(-1, width, 2).transpose(0, 2, 1).reshape(-1, width)
    groups, a, b = np.where((advantage[ids][:, :, None] > 0) &
                            (advantage[ids][:, None, :] < 0))
    return ids[groups, a], ids[groups, b]


def rank_scores(weights, first, second, logits):
    # Each map has one multiplicity shared by both of its seats.
    mult = weights[:, first//2]*weights[:, second//2]
    total = mult.sum(axis=1)
    if np.any(total == 0):
        raise ValueError("No comparable pairs")
    credit = (1+np.sign(logits[first]-logits[second]))/2
    return (mult @ credit)/total[:, None]


def measurements(q, eligible, logits, count):
    # A missing initial logit on an exact reward tie has zero effect on score.
    advantage = q[:, 1]-q[:, 0]
    if (not np.isfinite(logits[eligible, 1]).all()
            or not np.isfinite(logits[advantage != 0]).all()):
        raise ValueError("Missing score-relevant margins")
    first, second = pairs(advantage, PER)
    probs = np.full_like(logits, np.nan, dtype=float)
    valid = np.isfinite(logits)
    probs[valid] = np.exp(-np.logaddexp(0, -logits[valid]/TEMP))
    start = q[:, 0].copy()
    idx = advantage != 0
    start[idx] += probs[idx, 0]*advantage[idx]
    final = np.where(eligible, probs[:, 1], 0.)
    end = q[:, 0]+final*advantage
    scores = np.stack([per_map(start), per_map(end)], axis=1)

    def sample(w):
        a, b = (w @ scores/len(scores)).T
        swap = swap_gain(w, eligible, final, advantage, PER)
        c, d = rank_scores(w, first, second, logits).T
        return np.column_stack([a, b, b-a, swap, c, d, d-c])

    values = sample(np.ones((1, len(scores))))[0]
    draws = np.concatenate([sample(w) for w in resamples(count, n=PER)])
    names = ("start", "final", "change", "gain_vs_swap", "initial_auc", "final_auc", "auc_change")
    stats = {k: interval(v, s) for k,v,s in zip(names, values, draws.T, strict=True)}
    return dict(pairs=len(first), boards=len(np.unique(np.r_[first, second])), estimates=stats)


def report(root, previous, count=REPEATS):
    predictions = read_cells(root, verify(root, previous, weights=False))
    records = list(positions(root, previous, predictions))
    q = np.empty((len(records), 2))
    logits = np.full_like(q, np.nan)
    for j, _, row, board in records:
        if board is None:
            q[j] = row["early"]["score"]
            continue
        q[j] = rewards(row)
        for col, step in enumerate((0, 4)):
            if j in predictions[step]:
                a,b = predictions[step][j]["margins"]
                logits[j, col] = (b-a)/2  # Positive favors switching.
    return measurements(q, np.array(["early" not in row for _,_,row,_ in records]), logits, count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    result = report(args.root, args.previous)
    dest = args.root / "ranking.json"
    if args.verify:
        check(result, read(dest))
    else:
        write(dest, result)
    print(result)
