"""Replay the matched Waterloo opening experiment without local policy weights."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .v5_decode import BASE, FITS
from .v5_openings import (
    ARCHIVE,
    CONTINUATIONS,
    FOLLOWUP_SEEDS,
    HYBRIDS,
    OPENINGS,
    SEEDS,
)

SCHEMA = "v5_openings_v1"


def validate(data, followup=False):
    names, seeds, openings, key = (
        (HYBRIDS, FOLLOWUP_SEEDS, ("both",), "followup")
        if followup
        else (CONTINUATIONS, SEEDS, OPENINGS, "runs")
    )
    if data["schema"] != SCHEMA or set(data[key]) != set(names):
        raise ValueError("Wrong protocol or missing continuations")
    base = json.loads(BASE.read_text())
    hashes = {f"v5_{sd}": base["models_holdout"][f"v5_s{sd}_ppo_best"]["weights_sha256"] for sd in FITS}
    starts, handoffs, grid = {}, {}, {}
    keys = [(op, seed) for op in openings for seed in seeds]
    for name in names:
        run = data[key][name]
        policy = name.removesuffix("_farm").removesuffix("_defense")
        if run["engine_sha256"] != base["engine_sha256"] or run["weights_sha256"] != hashes.get(policy):
            raise ValueError("Unexpected engine or weights")
        if [(g["opening"], g["seed"]) for g in run["games"]] != keys:
            raise ValueError("Missing or reordered pair")
        grid[name] = {op: [] for op in openings}
        for g in run["games"]:
            op, seed, t = g["opening"], g["seed"], g["turns"]
            if (
                starts.setdefault(seed, g["start"]) != g["start"]
                or handoffs.setdefault((op, seed), g["handoff"]) != g["handoff"]
            ):
                raise ValueError("Unmatched starting state or handoff")
            first = g["first_later_turn"]
            if not (
                g["site"] == "waterloo"
                and g["side"] == 0
                and g["continuation"] == name
                and len(g["start"]) == len(g["handoff"]) == 64
                and g["opening_orders"] == {"stop": 0, "farm": 2, "defense": 6, "both": 8}[op]
                and 4 <= t <= 108
                and 0 <= g["later_orders"] <= 4 * (t - 3)
                and (
                    (first is None and g["later_orders"] == 0)
                    or (first is not None and 4 <= first <= t and g["later_orders"] > 0)
                )
                and (name != "persist" or first is None)
                and (name != "cycle" or first is None or first >= 10)
                and g["reward"] in (-1, 0, 1)
                and g["margin"] == g["own_score"] - g["opp_score"]
                and isinstance(g["collapsed"], bool)
                and g["standing"] is (not g["collapsed"])
            ):
                raise ValueError("Invalid protocol or campaign summary")
            grid[name][op].append(g)
    for seed in seeds:
        if len({handoffs[op, seed] for op in openings}) != len(openings):
            raise ValueError("Different openings reached identical public states")
    return grid


def summarize(rows):
    return {
        "wdl": [sum(r["reward"] == x for r in rows) for x in (1, 0, -1)],
        "points": sum((r["reward"] + 1) / 2 for r in rows),
        "margin": sum(r["margin"] for r in rows) / len(rows),
        "collapsed": sum(r["collapsed"] for r in rows),
        "later_orders": sum(r["later_orders"] for r in rows),
        "idle": sum(r["later_orders"] == 0 for r in rows),
    }


def paired(candidate, control):
    if [r["seed"] for r in candidate] != [r["seed"] for r in control]:
        raise ValueError("Unpaired simulator seeds")
    diff = np.array(
        [
            [(a["reward"] - b["reward"]) / 2, a["margin"] - b["margin"]]
            for a, b in zip(candidate, control, strict=True)
        ]
    )
    idx = np.random.default_rng(121921).integers(len(diff), size=(5000, len(diff)))
    estimates = diff[idx].mean(axis=1)
    return {
        k: {
            "mean": float(diff[:, j].mean()),
            "ci95": np.quantile(estimates[:, j], [0.025, 0.975]).tolist(),
        }
        for j, k in enumerate(("score", "margin"))
    }


def report(data):
    grid = validate(data)
    followup = {name: cell["both"] for name, cell in validate(data, True).items()}
    primary = {f"v5_{sd}": paired(grid[f"v5_{sd}"]["both"], grid[f"v5_{sd}"]["stop"]) for sd in FITS}
    return {
        "games": sum(len(r["games"]) for r in data["runs"].values()),
        "turns": sum(g["turns"] for r in data["runs"].values() for g in r["games"]),
        "followup": {
            "games": sum(map(len, followup.values())),
            "turns": sum(g["turns"] for rows in followup.values() for g in rows),
            "cells": {name: summarize(rows) for name, rows in followup.items()},
            "vs_frozen": {
                f"{name}_vs_v5_{sd}": paired(followup[name], followup[f"v5_{sd}"])
                for sd in FITS
                for name in (f"v5_{sd}_farm", f"v5_{sd}_defense", "cycle")
            },
        },
        "primary": primary,
        "passes": all(p["score"]["ci95"][0] > 0 for p in primary.values()),
        "cells": {
            name: {op: summarize(rows) for op, rows in cells.items()} for name, cells in grid.items()
        },
        "both_vs_persist": {
            k: paired(grid[k]["both"], grid["persist"]["both"]) for k in CONTINUATIONS if k != "persist"
        },
        "cycle_both_vs_stop": paired(grid["cycle"]["both"], grid["cycle"]["stop"]),
    }


def pack(folder, path):
    data = {
        "schema": SCHEMA,
        "followup": {
            name: json.loads((folder / f"followup-{name}.json").read_text()) for name in HYBRIDS
        },
        "runs": {name: json.loads((folder / f"{name}.json").read_text()) for name in CONTINUATIONS},
    }
    report(data)
    with path.open("xb") as fp:
        fp.write(
            gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.pack:
        pack(args.pack, args.archive)
    print(
        json.dumps(
            report(json.loads(gzip.decompress(args.archive.read_bytes()))), indent=2, allow_nan=False
        )
    )
