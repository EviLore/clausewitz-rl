"""Share all unchanged campaigns between two equal-size training curricula."""

import argparse
from pathlib import Path

from . import v5_adapt_grid as grid
from . import v5_study
from .v5_adapt_late import ARCHIVE as LATE
from .v5_joint_grid import HERE
from .v5_memory_grid import ARCHIVE as MEMORY

ARCHIVE = HERE / "results_v5_exposure.json.gz"
STREAMS = HERE / "v5_exposure_streams.cjs"
FITS = {"a": 401, "b": 503}
SPLITS = {"a": (96, 1), "b": (96, 1), "transfer": (432, 1)}
CURRICULA = ("standard", "mixed")
ROSTERS = ((3, 5), (4, 6, 7), (3, 5, 6, 7))
STARTS = (40, 42, 44)
DATES = (50, 54, 55)
TRANSFER = ("quiet", "s0", *(f"t0_{d}" for d in DATES))


def plans(split, i):
    if split == "transfer":
        roster = list(ROSTERS[i % len(ROSTERS)])
        start = STARTS[(i // len(ROSTERS)) % len(STARTS)]
        result = grid.rotation(i, [roster], [start], [DATES[0]])
        temporary = result.pop("t0")
        for end in DATES:
            result[f"t0_{end}"] = {**temporary, "until": end}
        return result
    # Low two bits rotate the start and early date. The next two independently
    # balance replacement and late date within each of those four cells.
    result = grid.plans(split, i)
    for j in range(3):
        if (i // 4 + j) % 2:
            result[f"t{j}_late"] = {**result[f"t{j}"], "until": 54 + (i // 8 + j) % 2}
    return result


def training_branches(row, curriculum):
    if curriculum not in CURRICULA:
        raise ValueError("Unknown training curriculum")
    b = row["branches"]
    return [
        b[name + "_late"] if curriculum == "mixed" and name + "_late" in b else b[name]
        for name in grid.NAMES
    ]


def streams():
    return v5_study.make_streams(STREAMS, SPLITS, (grid.ARCHIVE, LATE, MEMORY))


def design(jobs):
    return {
        **v5_study.panel_design("v5_exposure_v1", jobs, STREAMS, SPLITS, plans),
        "training_order": list(grid.NAMES),
        "transfer_order": list(TRANSFER),
    }


def validate(rows, jobs, split):
    grid.validate(rows, jobs, split, splits=SPLITS, schedule=plans)


def collect(jobs, split, workers):
    return grid.collect(jobs, split, workers, splits=SPLITS, schedule=plans)


def train_grid(folder, workers):
    v5_study.training_panels(folder, workers, streams(), FITS, design, collect)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    train_grid(args.folder, args.workers)
