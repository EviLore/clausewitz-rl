"""Audit every search choice and estimate paired effects from the archived grids."""

import argparse
import json
from pathlib import Path

import numpy as np

from .v5_joint import RULES, confirm, freeze, plan_id
from .v5_joint_grid import (
    ARCHIVE,
    BLOCKS,
    OPPONENTS,
    PLANNING,
    PLANS,
    REFERENCE,
    TRANSFER,
    grid_jobs,
    load,
    margin,
    points,
    validate_games,
)
from .v5_joint_search import BUDGET, METHODS


def matrix(rows, seeds, opponent):
    by_key = {(g["seed"], g["farm"], g["defense"]): g for g in rows if g["opponent"] == opponent}
    games = [[by_key[(s, *pair)] for s in seeds] for pair in PLANS]
    return {
        k: np.array([[fn(g) for g in row] for row in games], dtype=float)
        for k, fn in [
            ("score", points),
            ("margin", margin),
            ("collapse", lambda g: not g["standing"]),
            ("win", lambda g: g["winner"] == 0),
        ]
    }


def effect(diff):
    """Resample whole search blocks and transfer seeds, pairing both methods.

    The full start/proposal mixture is fixed. Never resample overlapping
    trajectories as if each were an independent training run.
    """
    if diff.ndim != 2:
        raise ValueError("Expected block by seed differences")
    rng = np.random.default_rng(122019)
    b, n = diff.shape
    rows = rng.integers(b, size=(5000, b, 1))
    cols = rng.integers(n, size=(5000, 1, n))
    boot = diff[rows, cols].mean(axis=(1, 2))
    return {"mean": float(diff.mean()), "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def training(traces, train):
    # Matrix order is schedule pair, planning block, simulator seed within block.
    averages = {k: a.reshape(len(PLANS), len(BLOCKS), -1).mean(axis=2).T for k, a in train.items()}
    records = np.asarray(traces)
    queries = records[:, :, :BUDGET]
    winners = records[:, :, BUDGET]
    b = np.arange(len(BLOCKS))[:, None]
    queried_win = averages["win"][b[:, :, None], queries] > 0
    return {
        "find_win_by_query": np.maximum.accumulate(queried_win, axis=2).mean(axis=(0, 1)).tolist(),
        "selected_score": float(averages["score"][b, winners].mean()),
        "selected_counts": np.bincount(winners.ravel(), minlength=len(PLANS)).tolist(),
    }


def expectation(traces, transfer):
    """Integrate over starts, proposal permutations and first axes inside each block."""
    choices = np.asarray(traces)[:, :, -1]
    return {k: values[choices].mean(axis=1) for k, values in transfer.items()}


def interaction(score):
    # Treatment is changing defense from persist to the reference halt time.
    f, d = REFERENCE

    def contrast(farm):
        return score[plan_id((farm, d))] - score[plan_id((farm, 0))]

    return effect((contrast(f) - contrast(0))[None, :])


def metrics(data):
    check = confirm(data["data"], data["choices"])
    if check != data["choices_sha256"]:
        raise ValueError("Frozen choices digest mismatch")
    validate_games(data["transfer"], grid_jobs(transfer=True))
    choices = data["choices"]
    # This sensitivity analysis was added after examining the planning grid.
    tests = freeze(data["data"], rules=("margin", "standing"))["traces"]
    train = matrix(data["data"]["planning"], PLANNING, "staff")
    result = {"choices_sha256": check, "planning": {}, "evaluation": {}}
    for rule in RULES:
        result["planning"][rule] = {m: training(choices["traces"][rule][m], train) for m in METHODS}
    for opponent in OPPONENTS:
        grid = matrix(data["transfer"], TRANSFER, opponent)
        report = result["evaluation"][opponent] = {}
        report["interaction"] = interaction(grid["score"])
        report["score_grid"] = grid["score"].mean(axis=1).reshape(6, 6).tolist()
        fixed = {**choices["fixed"], "reference": plan_id(REFERENCE)}
        report["fixed"] = {
            name: {"pair": list(PLANS[j]), **{k: float(a[j].mean()) for k, a in grid.items()}}
            for name, j in fixed.items()
        }
        estimates = {}
        for rule in RULES:
            estimates[rule] = {m: expectation(choices["traces"][rule][m], grid) for m in METHODS}
            scores = estimates[rule]
            report[rule] = {
                "methods": {
                    m: {k: float(a.mean()) for k, a in rows.items()} for m, rows in scores.items()
                },
                "differences": {
                    f"{a}_minus_{b}": effect(scores[a]["score"] - scores[b]["score"])
                    for a, b in (("joint", "coordinate"), ("joint", "random"), ("coordinate", "random"))
                },
            }
        report["extra_tie_breaks"] = {}
        for rule, traces in tests.items():
            results = {m: expectation(traces[m], grid)["score"] for m in METHODS}
            report["extra_tie_breaks"][rule] = {
                "scores": {m: float(a.mean()) for m, a in results.items()},
                "joint_minus_coordinate": effect(results["joint"] - results["coordinate"]),
            }
        report["tie_break_gain"] = {
            m: effect(estimates["ranked"][m]["score"] - estimates["points_only"][m]["score"])
            for m in METHODS
        }
        report["joint_advantage_change"] = effect(
            (estimates["ranked"]["joint"]["score"] - estimates["ranked"]["coordinate"]["score"])
            - (
                estimates["points_only"]["joint"]["score"]
                - estimates["points_only"]["coordinate"]["score"]
            )
        )
    result["planning"]["score_grid"] = train["score"].mean(axis=1).reshape(6, 6).tolist()
    runs = sum(len(group) for group in choices["traces"]["ranked"]["joint"])
    result["cost"] = {
        "searches_per_method_rule": runs,
        "logical_games_per_method_rule": runs * BUDGET * len(BLOCKS[0]),
    }
    for stage, games in (
        ("control", data["data"]["controls"]),
        ("plan", data["data"]["planning"]),
        ("transfer", data["transfer"]),
    ):
        result["cost"][stage] = {"games": len(games), "turns": sum(r["turns"] for r in games)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=ARCHIVE)
    args = parser.parse_args()

    print(json.dumps(metrics(load(Path(args.archive))), allow_nan=False, indent=2))
