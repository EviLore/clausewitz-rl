"""Separate the effects of revising a sustained choice and reacting to withdrawal."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import v5_exposure_grid as exposure
from . import v5_switch_grid as grid
from . import v5_switch_stress as stress
from .v5_adapt_fit import _input
from .v5_adapt_report import contrast, cost
from .v5_exposure_report import (
    MARGIN,
    audit,
    paired_decisions,
    panels,
    response_components,
    shared_bound,
)
from .v5_joint_grid import load
from .v5_switch import inputs, verify
from .v5_switch_fit import changes, predict


def flips(actual, base, action, original):
    delta = actual - base
    return {
        name: {
            "beneficial": int((delta[:, j] > 0).sum()),
            "costly": int((delta[:, j] < 0).sum()),
            "neutral": int(
                ((delta[:, j] == 0) & (action[:, j] != original[:, j])).sum()
            ),
        }
        for j, name in enumerate(exposure.TRANSFER)
    }


def observable_bound(delta, base, ridge, farm):
    """Optimistic in-panel score of the best mapping from exactly the correction inputs."""
    late = [1, 3, 4]
    action = base[:, late].ravel()
    features = delta.reshape(*base.shape, -1)[:, late].reshape(len(action), -1)
    keys = np.column_stack((action, features))
    groups = np.unique(keys, axis=0, return_inverse=True)[1].ravel()
    weights = np.array([0.5, 0.25, 0.25]) / len(base)
    r, f = (np.bincount(groups, (v[:, late] * weights).ravel()) for v in (ridge, farm))
    gaps = (farm - ridge)[:, late].ravel()
    conflict = (np.bincount(groups, gaps > 0) > 0) & (np.bincount(groups, gaps < 0) > 0)
    return {
        "distinct_inputs": len(r),
        "conflicting_inputs": int(conflict.sum()),
        "late_score_bound": float(np.maximum(r, f).sum()),
    }


def response_sources(action, gap):
    """Split response by the preferences in the actual pair, retaining the original weights."""
    held, temporary = gap[:, 1:2], gap[:, 3:5]
    product = held * temporary
    contribution = (action[:, 3:5].astype(int) - action[:, 1:2]) * temporary / 4
    return {
        name: (contribution * mask).sum(axis=1)
        for name, mask in (
            ("strict_reversal", product < 0),
            ("same_preference", product > 0),
            ("sustained_tie", held == 0),
        )
    }


def evaluate(models, policy, x, ridge, farm, idx):
    actions = {k: a.reshape(ridge.shape) for k, a in predict(policy, models, x).items()}
    played = {k: np.where(a, farm, ridge) for k, a in actions.items()}
    scores, policies = {}, {}
    for key, action in actions.items():
        value = scores[key] = {
            **panels(played[key]),
            **response_components(action, ridge, farm),
            **response_sources(action, farm - ridge),
        }
        policies[key] = {
            "scores": {k: float(v.mean()) for k, v in value.items()},
            "response": contrast(value["response"], 0, idx),
            "reversals": paired_decisions(action, farm - ridge),
            "flips": flips(played[key], played["base"], action, actions["base"]),
        }

    def compare(first, second):
        return {
            k: contrast(a, scores[second][k], idx) for k, a in scores[first].items()
        }

    return {
        "policies": policies,
        "observable_bound": observable_bound(
            _input(changes(x), models["stats"]).numpy(), actions["base"], ridge, farm
        ),
        "ordinary_vs_base": compare("ordinary", "base"),
        "enriched_vs_base": compare("enriched", "base"),
        "enriched_vs_ordinary": compare("enriched", "ordinary"),
    }


def verdict(fits, key):
    comparisons = [fits[k][key] for k in grid.FITS]
    checks = {
        "late_gain": all(c["late_pairs"]["ci95"][0] > 0 for c in comparisons),
        "response_gain": all(c["response"]["ci95"][0] > 0 for c in comparisons),
        "retention": all(
            c[p]["ci95"][0] > -MARGIN for c in comparisons for p in ("sustained", "t50")
        ),
    }
    if key == "enriched_vs_base":
        checks["positive_response"] = all(
            fits[k]["policies"]["enriched"]["response"]["ci95"][0] > 0
            for k in grid.FITS
        )
    return {**checks, "passed": all(checks.values())}


def pair_audit(rows, dates):
    return {
        str(d): audit([(r["branches"]["s0"], r["branches"][f"t0_{d}"]) for r in rows])
        for d in dates
    }


def panel(rows, fitted, bases, seed):
    x, ridge, farm = inputs(rows, exposure.TRANSFER)
    idx = np.random.default_rng(seed).integers(len(rows), size=(5000, len(rows)))
    fits = {
        k: evaluate(fitted[k]["models"], bases[k], x, ridge, farm, idx)
        for k in grid.FITS
    }
    return {
        "fits": fits,
        "primary": verdict(fits, "enriched_vs_base"),
        "sampling": verdict(fits, "enriched_vs_ordinary"),
        "audit": pair_audit(rows, exposure.DATES),
        "shared_bound": float(shared_bound(ridge, farm).mean()),
        "hindsight": float(panels(np.maximum(ridge, farm))["late_pairs"].mean()),
        "cost": cost(rows),
    }


def report(data, timing, refit=False):
    verify(data, refit)
    stress.verify(timing)
    fitted = data["frozen"]["fits"]
    bases = grid.bases()
    return {
        "training": {
            k: {
                **fitted[k]["models"]["metadata"],
                "audit": pair_audit(rows, (54, 55)),
                "cost": cost(rows),
            }
            for k, rows in data["training"].items()
        },
        "transfer": panel(data["transfer"], fitted, bases, 122057),
        "stress": panel(timing["rows"], fitted, bases, 122058),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=grid.ARCHIVE)
    p.add_argument("--stress", type=Path, default=stress.ARCHIVE)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            report(load(args.archive), load(args.stress), args.refit),
            indent=2,
            allow_nan=False,
        )
    )
