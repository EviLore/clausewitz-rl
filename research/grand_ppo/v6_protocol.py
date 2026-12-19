"""Seed allocation, checkpoint recovery and Waterloo reporting for v6."""

import hashlib
import json
from pathlib import Path

from research.independent_v2.scenarios import (
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .v3 import validate_seed
from .v3_eval import HOLDOUT_SEEDS, _strip_per_game

# The shared v3 runner accepts 100001..114999. Reserve separate blocks
# below that ceiling so resuming a run cannot overlap the other track.
FACTORIAL_STARTS = {42: 114001, 137: 114201}
TRACK_B_START = 114401


def factorial_panels(seeds: tuple[int, ...], updates: int) -> dict[int, range]:
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= FACTORIAL_STARTS.keys():
        raise ValueError("Expected distinct v6 initialization seeds from 42 and 137")
    if updates < 1:
        raise ValueError("Expected positive updates")
    panels = {}
    for sd in seeds:
        start = FACTORIAL_STARTS[sd]
        stop = min(s for s in (*FACTORIAL_STARTS.values(), TRACK_B_START) if s > start)
        if start + 2 * updates > stop:
            raise ValueError(f"Training would exceed the reserved v6 block for seed {sd}")
        panels[sd] = range(start, start + 2 * updates)
        for seed in panels[sd]:
            validate_seed(seed, training=True)
    return panels


def validate_waterloo_panels(wf_seeds, ret_seeds, ppo_seeds, val_list):
    for sd in wf_seeds + ret_seeds + ppo_seeds:
        validate_seed(sd, training=True)
    assert_disjoint_panels(
        factorial=range(min(FACTORIAL_STARTS.values()), TRACK_B_START),
        wf_search=wf_seeds,
        ret_search=ret_seeds,
        wf_ppo=ppo_seeds,
        wf_val=val_list,
        locked_test=LOCKED_TEST_SEEDS,
    )


def initial_checkpoints(seeds):
    checkpoints = {
        sd: Path(f"results/grand_ppo_v5/exit_v5_pure_s{sd}/best_val_stoch.pt") for sd in seeds
    }
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing demo-free v5 init checkpoint: {path}")
    return checkpoints


def completed_arm(run_dir: Path, expected: dict) -> dict | None:
    """Reject stale or partial runs before writing into an existing directory."""
    if not (run_dir / "summary.json").exists():
        if any(run_dir.glob("*.pt")):
            raise FileExistsError(f"Refusing to overwrite an incomplete or active run in {run_dir}")
        return None
    saved = json.loads((run_dir / "summary.json").read_text())
    mismatches = [k for k, v in expected.items() if saved["config"].get(k) != v]
    if saved.get("engine_sha256") != engine_sha256():
        mismatches.append("engine_sha256")
    if mismatches:
        raise ValueError(f"Incompatible completed {run_dir.name}: {mismatches}")
    for filename, key in (("final.pt", "weights_sha256"), ("best_val.pt", "best_val_weights_sha256")):
        if hashlib.sha256((run_dir / filename).read_bytes()).hexdigest() != saved[key]:
            raise ValueError(f"Checkpoint mismatch in {run_dir / filename}")
    if not (run_dir / "best_val_det.pt").is_file():
        raise FileNotFoundError(run_dir / "best_val_det.pt")
    return saved


def staff_summary(ev: dict) -> dict:
    """Keep French inactivity visible even when aggregate survival improves."""
    games = []
    for row in ev["per_game"]:
        if (row["site"], row["side"]) != ("waterloo", 0):
            continue
        counts = row["order_counts"]
        if len(counts) != row["turns"] or sum(counts) != row["orders"]:
            raise ValueError("Inconsistent Waterloo order counts")
        games.append(
            {
                "seed": row["seed"],
                "first_order_turn_index": next((t for t, count in enumerate(counts) if count), None),
                "orders": row["orders"],
                "points": (row["reward"] + 1) / 2,
                "collapsed": row["collapsed"],
            }
        )
    if sorted(g["seed"] for g in games) != sorted(HOLDOUT_SEEDS):
        raise ValueError("Expected one Waterloo France game per development seed")
    return {
        **_strip_per_game(ev),
        "waterloo_france_activity": {
            "orderless_games": sum(g["orders"] == 0 for g in games),
            "games": games,
        },
    }
