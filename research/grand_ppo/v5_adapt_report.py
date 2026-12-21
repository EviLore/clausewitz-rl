"""Evaluate frozen Waterloo selectors using paired whole-opening uncertainty intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from .v5_adapt import branches, design, digest, inputs, train
from .v5_adapt_fit import predict, predict_cutoff
from .v5_adapt_grid import ARCHIVE, FIELDS, FITS, NAMES, SPLITS, streams, validate
from .v5_joint_grid import load, margin, points

PANELS = {
    "full": NAMES,
    "attackers": NAMES[1:],
    "sustained": NAMES[1::2],
    "temporary": NAMES[2::2],
    "quiet": NAMES[:1],
}
PAIRS = (
    ("current", "fixed"),
    ("current", "clock"),
    ("history", "fixed"),
    ("history", "clock"),
    ("history", "current"),
    ("history", "repeat"),
    ("history", "quadratic"),
    ("history", "two"),
    ("history", "rule"),
    ("history", "shuffled"),
    ("two", "current"),
    ("rule", "fixed"),
    ("quadratic", "fixed"),
    ("current", "ridge"),
    ("current", "farm"),
)


def verify(data, refit=False):
    jobs = streams()
    frozen = data["frozen"]
    if digest(frozen) != data["frozen_sha256"] or frozen["design"] != design(jobs):
        raise ValueError("Frozen selectors or design differ")
    for k, seed in FITS.items():
        rows = data["training"][k]
        fit = frozen["fits"][k]
        validate(rows, jobs, k)
        if digest(rows) != fit["games_sha256"] or fit["models"]["metadata"]["seed"] != seed:
            raise ValueError("Training panel mismatch")
        if refit and train(rows, seed) != fit:
            raise ValueError(f"Fitted parameters differ for {k}")
    validate(data["transfer"], jobs, "transfer")


def scramble(x, rng):
    # Each game independently, preserving the current report and every past frame.
    perm = rng.permuted(
        np.broadcast_to(np.arange(x.shape[1] - 1), x.shape[:1] + (x.shape[1] - 1,)), axis=1
    )
    changed = x.copy()
    changed[:, :-1] = x[np.arange(len(x))[:, None], perm]
    return changed


def choices(fit, x, *, estimator=predict):
    """Only the public series reaches inference. True selects farm, False ridge."""
    predictions = estimator(fit["models"], x)
    q = {k: (v > 0).astype(float) for k, v in predictions.items()}
    q["farm"] = np.ones(len(x))
    q["ridge"] = np.zeros(len(x))
    q["fixed"] = q[fit["fixed"]]
    col = FIELDS.index("farm_near")
    q["rule"] = (x[:, 46, col] - x[:, 55, col] >= 18).astype(float)
    rng = np.random.default_rng(121956)
    q["shuffled"] = np.mean(
        [predict(fit["models"], scramble(x, rng))["history"] > 0 for _ in range(16)], axis=0
    )
    return q


def outcomes(rows):
    games = branches(rows)
    return {
        k: np.array([[fn(g[arm]) for g in games] for arm in ("ridge", "farm", "clock")])
        for k, fn in (
            ("score", points),
            ("margin", margin),
            ("collapsed", lambda r: float(not r["standing"])),
            ("win", lambda r: float(r["winner"] == 0)),
        )
    }


def payoff(measures, fractions):
    ridge, farm, clock = measures
    return {"clock": clock, **{k: ridge + p * (farm - ridge) for k, p in fractions.items()}}


def block_values(x, names, n, draws):
    cells = np.asarray(x).reshape(n, draws, len(NAMES))
    return cells[:, :, [NAMES.index(k) for k in names]].mean(axis=(1, 2))


def contrast(a, b, indices):
    d = a - b
    bounds = np.quantile(d[indices].mean(axis=1), [0.025, 0.975])
    # Cancel floating-point residue at the strict zero boundary of the decision rule.
    bounds[np.abs(bounds) < 1e-14] = 0
    return {
        "mean": float(d.mean()),
        "ci95": bounds.tolist(),
    }


def reversals(scores, q, indices):
    """Post hoc comparison with a hindsight choice shared across each pressure pair."""

    def paired(x):
        return x.reshape(-1, len(NAMES))[:, 1:].reshape(-1, 2)

    ridge, farm, _ = scores
    gaps = paired(farm - ridge)
    opposite = gaps[:, 0] * gaps[:, 1] < 0
    # The two games share every observation until release. Even with both endings
    # known, one action committed before that point cannot exceed this ceiling.
    n = indices.shape[1]
    base = paired(ridge).mean(axis=1)
    ceiling = base + np.maximum(gaps.mean(axis=1), 0)
    by_opening = ceiling.reshape(n, -1).mean(axis=1)
    decisions = {}
    for name in q:
        if name in ("shuffled", "ridge", "farm"):
            continue
        acts = paired(q[name]).astype(bool)
        played = base + (acts * gaps).mean(axis=1)
        decisions[name] = {
            "switches_all_pairs": int(np.count_nonzero(acts[:, 0] != acts[:, 1])),
            "both_correct_on_reversals": int(
                np.count_nonzero(opposite & (acts == (gaps > 0)).all(axis=1))
            ),
            "vs_shared_ceiling": contrast(played.reshape(n, -1).mean(axis=1), by_opening, indices),
        }
    return {
        "pairs": len(gaps),
        "strict_reversals": int(opposite.sum()),
        "farm_only_on_sustained": int(np.count_nonzero(opposite & (gaps[:, 0] > 0))),
        "shared_ceiling": float(ceiling.mean()),
        "decisions": decisions,
    }


def evaluate(rows, fit, cutoff=None):
    n, draws = SPLITS["transfer"]
    x = inputs(rows)
    q = choices(fit, x)
    pairs = PAIRS
    if cutoff is not None:
        q["cutoff"] = (predict_cutoff(cutoff, x) > 0).astype(float)
        acts = q["cutoff"].reshape(-1, len(NAMES))
        if not np.array_equal(acts[:, 1::2], acts[:, 2::2]):
            raise ValueError("Cutoff differentiated indistinguishable pressure pairs")
        pairs += (("history", "cutoff"), ("current", "cutoff"))
    return score_choices(rows, q, pairs, n, draws)


def score_choices(rows, q, pairs, n, draws):
    """Keep every draw and opponent in the same resampled opening."""
    idx = np.random.default_rng(121957).integers(n, size=(5000, n))
    y = outcomes(rows)
    metrics = {k: payoff(a, q) for k, a in y.items()}
    result = {}
    for panel, names in PANELS.items():
        stats = {
            k: {m: block_values(a, names, n, draws) for m, a in per_policy.items()}
            for k, per_policy in metrics.items()
        }
        scores = stats["score"]
        result[panel] = {
            "scores": {m: float(a.mean()) for m, a in scores.items()},
            "farm_rate": {m: float(block_values(p, names, n, draws).mean()) for m, p in q.items()},
            "hindsight": float(block_values(np.maximum(*y["score"][:2]), names, n, draws).mean()),
            "contrasts": {f"{a}_vs_{b}": contrast(scores[a], scores[b], idx) for a, b in pairs},
            **{
                k: {m: float(a.mean()) for m, a in stats[k].items()}
                for k in ("margin", "collapsed", "win")
            },
        }
    return result, reversals(y["score"], q, idx)


def audit(rows):
    out = {}
    for name in NAMES:
        group = [r["branches"][name] for r in rows]
        out[name] = {
            "games": len(group),
            "any_engaged": sum(bool(g["engaged"]) for g in group),
            "any_returned": sum(bool(g["returned"]) for g in group),
            "farm_better": sum(points(g["farm"]) > points(g["ridge"]) for g in group),
            "ridge_better": sum(points(g["farm"]) < points(g["ridge"]) for g in group),
        }
    return out


def visibility(rows):
    """Count identical reports within pairs without using that information to select games."""
    totals = {
        "same_history": 0,
        "same_current": 0,
        "no_return_same_history_and_endings": 0,
        "reversals_same_current": 0,
    }
    for row in rows:
        for sustained, temporary in zip(PANELS["sustained"], PANELS["temporary"], strict=True):
            a, b = row["branches"][sustained], row["branches"][temporary]
            same = a["history"] == b["history"]
            current = a["history"][-1] == b["history"][-1]
            ga, gb = (points(g["farm"]) - points(g["ridge"]) for g in (a, b))
            totals["same_history"] += same
            totals["same_current"] += current
            totals["no_return_same_history_and_endings"] += (
                not b["returned"] and same and all(a[k] == b[k] for k in ("farm", "ridge"))
            )
            totals["reversals_same_current"] += ga * gb < 0 and current
    return totals


def cost(rows):
    games = [game for row in rows for game in row["branches"].values()]
    # Each 37-turn prefix runs once per stream for shared decisions and once for clock.
    # The common continuation 38..55 is shared by the two matched endings.
    turns = 2 * 37 * len(rows) + sum(
        (g["clock"]["turns"] - 37) + (56 - 38) + (g["farm"]["turns"] - 55) + (g["ridge"]["turns"] - 55)
        for g in games
    )
    return {
        "streams": len(rows),
        "decisions": len(games),
        "terminal_games": len(games) * 3,
        "steps": turns,
    }


def summarize(rows, fits, cutoffs=None):
    details = {}
    for k, fit in fits.items():
        transfer, pairs = evaluate(rows, fit, None if cutoffs is None else cutoffs[k])
        details[k] = {
            "train_fixed": fit["fixed"],
            "quadratic_penalty": fit["models"]["quadratic"]["penalty"],
            "transfer": transfer,
            "reversals": pairs,
        }

    def passes(contrasts):
        return all(
            d["transfer"]["full"]["contrasts"][c]["ci95"][0] > 0
            for d in details.values()
            for c in contrasts
        )

    return {
        "adaptive": passes(["current_vs_fixed"]),
        "memory": passes(["history_vs_current", "history_vs_quadratic", "history_vs_shuffled"]),
        "fits": details,
        "transfer_audit": audit(rows),
        "transfer_visibility": visibility(rows),
        "cost": {"transfer": cost(rows)},
    }


def report(data, refit=False):
    verify(data, refit)
    result = summarize(data["transfer"], data["frozen"]["fits"])
    result["cost"] = {**{k: cost(rows) for k, rows in data["training"].items()}, **result["cost"]}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    print(json.dumps(report(load(args.archive), args.refit), indent=2, allow_nan=False))
