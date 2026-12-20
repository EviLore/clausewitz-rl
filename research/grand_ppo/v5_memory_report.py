"""Evaluate short and unordered histories on unseen Coalition attack schedules."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import v5_adapt_report as base
from . import v5_memory_grid as grid
from .v5_adapt import inputs
from .v5_adapt_grid import NAMES
from .v5_joint_grid import load, points
from .v5_memory import verify
from .v5_memory_fit import predict

MARGIN = 0.02
CONTROLS = ("current", "quadratic", "two", "set")
PAIRS = base.PAIRS + (
    ("window", "history"),
    ("window", "two"),
    ("window", "current"),
    ("window", "set"),
    ("history", "set"),
    ("set", "current"),
)


def verdict(fits):
    """The decision criteria were specified for attacks, excluding the quiet games."""
    comparisons = [fits[k]["transfer"]["attackers"]["contrasts"] for k in grid.FITS]
    return {
        "window_noninferior": all(c["window_vs_history"]["ci95"][0] > -MARGIN for c in comparisons),
        "window_loss_over_margin": all(c["window_vs_history"]["ci95"][1] < -MARGIN for c in comparisons),
        "history_beats_controls": all(
            c["history_vs_" + name]["ci95"][0] > 0 for c in comparisons for name in CONTROLS
        ),
        "history_beats_bound": all(
            fits[k]["reversals"]["decisions"]["history"]["vs_shared_ceiling"]["ci95"][0] > 0
            for k in grid.FITS
        ),
    }


def exact_interval(differences):
    """Post hoc sensitivity check over every ordered bootstrap draw of openings.

    Each opening contributes an integer number of half points. Convolving the
    histogram n times counts all n**n resamples without simulation error.
    """
    n, games = differences.shape
    half_points = 2 * differences
    if not np.isin(half_points, [-2, -1, 0, 1, 2]).all():
        raise ValueError("Expected paired half-point scores")
    values = half_points.sum(axis=1).astype(int)
    low = int(values.min())
    hist = np.bincount(values - low).astype(object)
    counts = np.array([1], dtype=object)
    for _ in range(n):
        counts = np.convolve(counts, hist)
    cdf = np.cumsum(counts)
    total = n**n
    scale = 2 * n * games
    if cdf[-1] != total:
        raise ArithmeticError("Bootstrap counts do not cover the sample space")

    def percentile(fortieths):
        rank = (fortieths * total + 39) // 40
        return (int(np.searchsorted(cdf, rank)) + n * low) / scale

    mass = sum(count for i, count in enumerate(counts) if (i + n * low) / scale <= -MARGIN)
    return {"ci95": [percentile(1), percentile(39)], "fraction_at_or_below_margin": mass / total}


def by_release(rows, designs):
    """Separate absent signals from cases where the reports visibly diverged."""
    groups = {str(end): [] for end in grid.ENDS}
    for row, design in zip(rows, designs, strict=True):
        for held, released in zip(NAMES[1::2], NAMES[2::2], strict=True):
            groups[str(design[released]["until"])].append(
                (row["branches"][held], row["branches"][released])
            )
    result = {}
    for end, pairs in groups.items():
        changes = []
        for a, b in pairs:
            history_same = a["history"] == b["history"]
            da, db = (points(game["farm"]) - points(game["ridge"]) for game in (a, b))
            changes.append((history_same, a["history"][-1] == b["history"][-1], da * db < 0))
        result[end] = {
            "pairs": len(pairs),
            "any_engaged": sum(bool(b["engaged"]) for _, b in pairs),
            "any_returned": sum(bool(b["returned"]) for _, b in pairs),
            "same_history": sum(same for same, _, _ in changes),
            "same_current": sum(same for _, same, _ in changes),
            "strict_reversals": sum(opp for _, _, opp in changes),
            "reversals_same_history": sum(same and opp for same, _, opp in changes),
            "reversals_same_current": sum(same and opp for _, same, opp in changes),
        }
    return result


def responses(rows, designs, q):
    """Score each policy on matched sustained and temporary pressure by withdrawal date."""
    dates = np.array([[d[k]["until"] for k in NAMES[2::2]] for d in designs])
    if not np.all(np.sort(dates, axis=1) == grid.ENDS):
        raise ValueError("Expected each withdrawal date once per opening")

    def paired(values):
        return values.reshape(-1, len(NAMES))[:, 1:].reshape(-1, len(grid.ENDS), 2)

    ridge, farm, _ = base.outcomes(rows)["score"]
    gaps = paired(farm - ridge)
    opposite = gaps[:, :, 0] * gaps[:, :, 1] < 0
    result = {}
    for k in ("current", "two", "window", "history", "set"):
        acts = paired(q[k]).astype(bool)
        correct = opposite & (acts == (gaps > 0)).all(axis=2)
        unchanged = opposite & (acts[:, :, 0] == acts[:, :, 1])
        played = paired(ridge) + acts * gaps
        result[k] = {
            str(end): {
                "score": float(played[dates == end].mean()),
                "both_correct_on_reversals": int(np.count_nonzero(correct & (dates == end))),
                "same_choice_on_reversals": int(np.count_nonzero(unchanged & (dates == end))),
            }
            for end in grid.ENDS
        }
    return result


def report(data, refit=False):
    verify(data, refit)
    rows = data["transfer"]
    x = inputs(rows)
    ridge, farm, _ = base.outcomes(rows)["score"]
    details = {}
    for k, fit in data["frozen"]["fits"].items():
        q = base.choices(fit, x, estimator=predict)
        transfer, pairs = base.score_choices(rows, q, PAIRS, *grid.SPLITS["transfer"])
        w = fit["models"]["window"]
        gaps = (q["window"] - q["history"]) * (farm - ridge)
        details[k] = {
            "train_fixed": fit["fixed"],
            "window": {name: w[name] for name in ("length", "lengths", "cv_gain", "fold_gain")},
            "transfer": transfer,
            "reversals": pairs,
            "by_release": responses(rows, data["frozen"]["design"]["plans"]["transfer"], q),
            "window_vs_history_exact": exact_interval(gaps.reshape(len(rows), len(NAMES))[:, 1:]),
        }
    return {
        "margin": MARGIN,
        **verdict(details),
        "fits": details,
        "transfer_audit": base.audit(rows),
        "transfer_visibility": base.visibility(rows),
        "withdrawals": by_release(rows, data["frozen"]["design"]["plans"]["transfer"]),
        "cost": {k: base.cost(panel) for k, panel in {**data["training"], "transfer": rows}.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=grid.ARCHIVE)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    print(json.dumps(report(load(args.archive), args.refit), indent=2, allow_nan=False))
