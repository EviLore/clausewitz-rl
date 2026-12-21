"""Construct matched public histories and replay both decisions in the campaign engine."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .v5_joint_grid import HERE, load, provenance, run_jobs, validate_result, write_new

GAME = HERE / "v5_adapt_game.cjs"
CLOCK = HERE / "results_v5_clock.json.gz"
STREAMS = HERE / "v5_adapt_streams.cjs"
ARCHIVE = HERE / "results_v5_adapt.json.gz"
FIELDS = (
    "cohesion",
    "contacts",
    "horse",
    "stale",
    "farm_owned",
    "farm_near",
    "ridge_owned",
    "ridge_near",
    "east_owned",
    "east_near",
)
NAMES = ("quiet", "s0", "t0", "s1", "t1", "s2", "t2")
SPLITS = {"a": (60, 1), "b": (60, 1), "transfer": (63, 2)}
FITS = {"a": 42, "b": 137}


def streams():
    result = json.loads(subprocess.check_output(["node", str(STREAMS)]))
    if result["fields"] != list(FIELDS):
        raise ValueError("Report layout changed")
    jobs = result["jobs"]
    check_streams(jobs)
    return jobs


def check_streams(jobs, splits=SPLITS):
    """Keep the bootstrap unit intact and all continuation streams disjoint."""
    if len(jobs) != sum(n * draws for n, draws in splits.values()):
        raise ValueError("Wrong stream count")
    used = set()
    for split, (n, draws) in splits.items():
        panel = [j for j in jobs if j["split"] == split]
        if len(panel) != n * draws:
            raise ValueError("Wrong stream count")
        for i, j in enumerate(panel):
            opening = panel[i - i % draws]["seed"]
            if j["draw"] != i % draws or j["seed"] != opening:
                raise ValueError("Unpaired continuation")
            seeds = [j["futureSeed"]]
            if i % draws == 0:
                seeds.append(opening)
            for s in seeds:
                if type(s) is not int or not 1_000_000 <= s <= 0xFFFFFFFF or s in used:
                    raise ValueError("Invalid or reused stream")
                used.add(s)


def digests():
    deps = (
        "assignment-game",
        "pressure-game",
        "position-game",
        "continuations",
        "window-game",
        "adaptive",
        "review-game",
    )
    paths = [GAME, STREAMS, CLOCK] + [HERE.parent / "grand" / (f + ".cjs") for f in deps]
    clocks = [HERE.parents[1] / "docs" / "grand" / f for f in ("cycles.js", "cycle-followup.js")]
    return {
        **provenance(),
        **{p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths + clocks},
    }


def plans(split, opening):
    if split == "transfer":
        groups = [[3, 6], [4, 5, 7], [3, 4, 6, 7]]
        starts, ends = [40, 42, 44], [50, 51, 53]
    elif split in FITS:
        groups = [[3, 4], [4, 5, 6], [3, 4, 5, 6, 7]]
        starts, ends = [41, 43], [48, 52]
    else:
        raise ValueError("Unknown split")
    return rotation(opening, groups, starts, ends)


def rotation(opening, groups, starts, ends):
    result = {"quiet": {"from": None, "until": None, "corps": []}}
    for i, roster in enumerate(groups):
        start = starts[(opening + i) % len(starts)]
        end = ends[(opening // len(starts) + i) % len(ends)]
        for kind in ("s", "t"):
            result[f"{kind}{i}"] = {
                "from": start,
                "until": end if kind == "t" else None,
                "corps": roster,
            }
    return result


def clock():
    model = load(CLOCK)["training"]["model"]
    return [model["vocab"][i] for i in model["fits"]["onehot_42"]["choices"]]


def collect(jobs, split, workers, *, splits=SPLITS, schedule=plans):
    _, draws = splits[split]
    sequence = clock()
    subset = [j for j in jobs if j["split"] == split]
    requests = [
        (j["seed"], j["futureSeed"], schedule(split, i // draws), sequence) for i, j in enumerate(subset)
    ]
    rows = run_jobs(requests, workers, GAME)
    validate(rows, jobs, split, splits=splits, schedule=schedule)
    return rows


def validate(rows, jobs, split, *, splits=SPLITS, schedule=plans):
    subset = [j for j in jobs if j["split"] == split]
    n, draws = splits[split]
    if len(rows) != n * draws or len(subset) != len(rows):
        raise ValueError("Wrong panel size")
    for i, (r, j) in enumerate(zip(rows, subset, strict=True)):
        design = schedule(split, i // draws)
        if (r["seed"], r["futureSeed"]) != (j["seed"], j["futureSeed"]) or set(r["branches"]) != set(
            design
        ):
            raise ValueError("Unpaired panel")
        branches = r["branches"]
        if (
            i % draws
            and branches["quiet"]["history"][:29]
            != rows[i - i % draws]["branches"]["quiet"]["history"][:29]
        ):
            raise ValueError("Draws differ before continuation")
        for name, b in branches.items():
            plan = design[name]
            hist = b["history"]
            if (
                np.shape(hist) != (56, len(FIELDS))
                or not np.isfinite(hist).all()
                or not re.fullmatch("[0-9a-f]{64}", b["handoff"])
            ):
                raise ValueError("Invalid report series")
            if (
                not set(b["returned"]) <= set(b["engaged"]) <= set(plan["corps"])
                or (plan["until"] is None and b["returned"])
                or any(len(set(b[k])) != len(b[k]) for k in ("engaged", "returned"))
            ):
                raise ValueError("Wrong intervention audit")
            if plan["from"] and hist[: plan["from"]] != branches["quiet"]["history"][: plan["from"]]:
                raise ValueError("Reports differ before attack")
            end = plan["until"]
            if end:
                # Withdrawal variants share a sustained attack, e.g. t0_55 and t0 use s0.
                held = "s" + name.split("_")[0][1:]
                if hist[:end] != branches[held]["history"][:end]:
                    raise ValueError("Pressure pair differs before release")
            for arm in ("farm", "ridge", "clock"):
                g = b[arm]
                validate_result(g)
                if not (
                    type(g["turns"]) is int
                    and 56 <= g["turns"] <= 108
                    and type(g["orders"]) is int
                    and 0 <= g["orders"] <= 4 * g["turns"]
                ):
                    raise ValueError("Bad order budget")


def train_grid(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = streams()
    source = digests()
    for split in FITS:
        path = folder / (split + ".gz")
        if path.exists():
            raise FileExistsError(path)
        rows = collect(jobs, split, workers)
        if source != digests():
            raise ValueError("Adapter changed")
        write_new(path, {"rows": rows, "source": source})
        print("Completed", split, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    train_grid(args.folder, args.workers)
