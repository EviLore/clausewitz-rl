"""Measure transfer, action reversals and regressions from changing withdrawal timing."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import v5_exposure_grid as grid
from .v5_adapt_report import contrast, cost
from .v5_exposure import verify
from .v5_exposure_fit import ARCHES, LOSSES, predict
from .v5_joint_grid import load, points

MARGIN = 0.02


def gap(g):
    return points(g["farm"]) - points(g["ridge"])


def audit(pairs):
    result = defaultdict(int)
    result["pairs"] = len(pairs)
    for held, temporary in pairs:
        reversal = gap(held) * gap(temporary) < 0
        same = held["history"] == temporary["history"]
        same_current = held["history"][-1] == temporary["history"][-1]
        result["any_engaged"] += bool(temporary["engaged"])
        result["any_returned"] += bool(temporary["returned"])
        result["same_history"] += same
        result["same_current"] += same_current
        result["reversals"] += reversal
        result["reversals_same_history"] += reversal and same
        result["reversals_same_current"] += reversal and same_current
        result["farm_only_on_sustained"] += reversal and gap(held) > 0
    return dict(result)


def training_audit(rows, designs, curriculum):
    by_date = defaultdict(list)
    for row, design in zip(rows, designs, strict=True):
        games = grid.training_branches(row, curriculum)
        plans = grid.training_branches({"branches": design}, curriculum)
        for i in (1, 3, 5):
            end = str(plans[i + 1]["until"])
            by_date[end].append((games[i], games[i + 1]))
    return {end: audit(pairs) for end, pairs in sorted(by_date.items())}


def panels(values):
    """One score per opening. Both late pairs share the same sustained game."""
    quiet, held, early, two, one = values.T
    return {
        "late_pairs": (2 * held + two + one) / 4,
        "sustained": held,
        "t50": early,
        "t54": two,
        "t55": one,
        "quiet": quiet,
    }


def paired_decisions(choices, gaps):
    results = {}
    for i, date in enumerate(grid.DATES, 2):
        reversal = gaps[:, 1] * gaps[:, i] < 0
        switch = choices[:, 1] != choices[:, i]
        correct_held = choices[:, 1] == (gaps[:, 1] > 0)
        results[str(date)] = {
            "switches": int(switch.sum()),
            "both_correct": int((reversal & switch & correct_held).sum()),
            "unchanged": int((reversal & ~switch).sum()),
            "both_wrong": int((reversal & switch & ~correct_held).sum()),
        }
    return results


def pair_scores(values):
    """For each withdrawal, average its score with the corresponding sustained game."""
    return {str(d): (values[:, 1] + values[:, i]) / 2 for i, d in enumerate(grid.DATES, 2)}


def pair_bounds(ridge, farm):
    """Hindsight may choose a different shared action for each withdrawal date."""
    r, f = pair_scores(ridge), pair_scores(farm)
    return {d: np.maximum(r[d], f[d]) for d in r}


def shared_bound(ridge, farm):
    bounds = pair_bounds(ridge, farm)
    return (bounds["54"] + bounds["55"]) / 2


def response_components(actions, ridge, farm):
    """Post hoc accounting using the sustained game's choice in both members.

    The sustained report in a withdrawal game is counterfactual. No selector
    gets this input. Only the evaluator uses it to value changed actions.
    """
    held = np.where(actions[:, 1:2], farm, ridge)
    actual = np.where(actions, farm, ridge)
    common = panels(held)["late_pairs"]
    return {"held_choice": common, "response": panels(actual)["late_pairs"] - common}


def evaluate(models, x, ridge, farm, indices):
    bound = shared_bound(ridge, farm)
    values, policies, components = {}, {}, {}
    for curriculum in grid.CURRICULA:
        outputs = predict(models[curriculum], x)
        for loss in LOSSES:
            for arch in ARCHES:
                key = f"{curriculum}_{loss}_{arch}"
                actions = outputs[loss][arch].reshape(ridge.shape) > 0
                played = np.where(actions, farm, ridge)
                measured = panels(played)
                values[key] = measured
                if loss == "standard" and arch == "history":
                    components[curriculum] = response_components(actions, ridge, farm)
                policies[key] = {
                    "scores": {k: float(v.mean()) for k, v in measured.items()},
                    "pair_scores": {d: float(v.mean()) for d, v in pair_scores(played).items()},
                    "farm_rate": {k: float(v.mean()) for k, v in panels(actions.astype(float)).items()},
                    "decisions": paired_decisions(actions, farm - ridge),
                    "vs_shared_bound": contrast(measured["late_pairs"], bound, indices),
                }

    def compare(first, second):
        return {k: contrast(v, values[second][k], indices) for k, v in values[first].items()}

    return {
        "policies": policies,
        "history_decomposition": {
            term: {
                **{c: float(components[c][term].mean()) for c in grid.CURRICULA},
                "difference": contrast(components["mixed"][term], components["standard"][term], indices),
            }
            for term in ("held_choice", "response")
        },
        "exposure": {
            f"{loss}_{arch}": compare(f"mixed_{loss}_{arch}", f"standard_{loss}_{arch}")
            for loss in LOSSES
            for arch in ARCHES
        },
        "penalty": {
            f"{c}_{arch}": compare(f"{c}_contrast_{arch}", f"{c}_standard_{arch}")
            for c in grid.CURRICULA
            for arch in ARCHES
        },
    }


def verdict(fits):
    primary = [fits[k]["exposure"]["standard_history"] for k in grid.FITS]
    improvement = all(c["late_pairs"]["ci95"][0] > 0 for c in primary)
    safe = all(c[p]["ci95"][0] > -MARGIN for c in primary for p in ("sustained", "t50"))
    return {"late_gain": improvement, "retention": safe, "gain_with_retention": improvement and safe}


def report(data, refit=False):
    verify(data, refit)
    rows = data["transfer"]
    games = [row["branches"][name] for row in rows for name in grid.TRANSFER]
    x = np.array([g["history"] for g in games], dtype=np.float64)
    ridge, farm, clock = (
        np.array([points(g[k]) for g in games]).reshape(len(rows), -1)
        for k in ("ridge", "farm", "clock")
    )
    idx = np.random.default_rng(122056).integers(len(rows), size=(5000, len(rows)))
    fits = {}
    for k, fit in data["frozen"]["fits"].items():
        fits[k] = evaluate(fit["models"], x, ridge, farm, idx)
        fits[k]["training"] = {
            c: training_audit(data["training"][k], data["frozen"]["design"]["plans"][k], c)
            for c in grid.CURRICULA
        }
    return {
        **verdict(fits),
        "fits": fits,
        "audit": {
            str(d): audit([(r["branches"]["s0"], r["branches"][f"t0_{d}"]) for r in rows])
            for d in grid.DATES
        },
        "shared_bound": float(shared_bound(ridge, farm).mean()),
        "pair_bounds": {d: float(v.mean()) for d, v in pair_bounds(ridge, farm).items()},
        "controls": {
            k: {p: float(a.mean()) for p, a in panels(v).items()}
            for k, v in [
                ("ridge", ridge),
                ("farm", farm),
                ("clock", clock),
                ("hindsight", np.maximum(ridge, farm)),
            ]
        },
        "cost": {k: cost(panel) for k, panel in {**data["training"], "transfer": rows}.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=grid.ARCHIVE)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    print(json.dumps(report(load(args.archive), args.refit), indent=2, allow_nan=False))
