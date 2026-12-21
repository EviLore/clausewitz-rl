"""Generate disjoint training and transfer campaigns for the history-length study."""

import argparse
from pathlib import Path

from . import v5_adapt_grid as grid
from . import v5_study
from .v5_adapt_late import ARCHIVE as LATE
from .v5_joint_grid import HERE

ARCHIVE = HERE / "results_v5_memory.json.gz"
STREAMS = HERE / "v5_memory_streams.cjs"
SPLITS = {"a": (60, 1), "b": (60, 1), "transfer": (216, 1)}
FITS = {"a": 211, "b": 307}
ENDS = (49, 54, 55)


def plans(split, i):
    if split == "transfer":
        return grid.rotation(i, [[3, 7], [3, 5, 6], [3, 4, 5, 7]], [39, 45, 46], ENDS)
    return grid.plans(split, i)


def streams():
    return v5_study.make_streams(STREAMS, SPLITS, (grid.ARCHIVE, LATE))


def design(jobs):
    return v5_study.panel_design("v5_memory_v1", jobs, STREAMS, SPLITS, plans)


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
