"""Collect late withdrawal pairs on training formations and a separate transfer grid."""

import argparse
from pathlib import Path

from . import v5_adapt_grid as grid
from . import v5_exposure_grid as exposure
from . import v5_study
from .v5_adapt import digest
from .v5_joint_grid import HERE, load

ARCHIVE = HERE / "results_v5_switch.json.gz"
STREAMS = HERE / "v5_switch_streams.cjs"
FITS = {"a": 601, "b": 701}
SPLITS = {"a": (288, 1), "b": (288, 1), "transfer": (432, 1)}
TRAIN = ("s0", "t0_54", "t0_55")
BASE_SHA = "b24d60dffdcca20f7ef44ca4bb6d6bfb219c4eba8ec98ad52acb336ed079f9b5"


def bases():
    frozen = load(exposure.ARCHIVE)["frozen"]
    if digest(frozen) != BASE_SHA:
        raise ValueError("Exposure selectors changed")
    return {
        k: frozen["fits"][k]["models"]["mixed"]["standard"]["history"] for k in FITS
    }


def plans(split, i):
    if split == "transfer":
        return exposure.plans(split, i)
    original = grid.plans(split, i)
    held = original[f"s{i % 3}"]
    return {
        "quiet": original["quiet"],
        "s0": held,
        "t0_54": {**held, "until": 54},
        "t0_55": {**held, "until": 55},
    }


def streams():
    return v5_study.make_streams(
        STREAMS,
        SPLITS,
        (grid.ARCHIVE, exposure.LATE, exposure.MEMORY, exposure.ARCHIVE),
    )


def design(jobs):
    return {
        **v5_study.panel_design("v5_switch_v1", jobs, STREAMS, SPLITS, plans),
        "base_sha256": BASE_SHA,
        "training_order": list(TRAIN),
        "transfer_order": list(exposure.TRANSFER),
    }


def validate(rows, jobs, split):
    grid.validate(rows, jobs, split, splits=SPLITS, schedule=plans)


def collect(jobs, split, workers):
    return grid.collect(jobs, split, workers, splits=SPLITS, schedule=plans)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    v5_study.training_panels(
        args.folder, args.workers, streams(), FITS, design, collect
    )
