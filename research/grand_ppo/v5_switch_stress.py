"""Replay or import the independent timing panel, keeping it out of fitting."""

import argparse
from pathlib import Path

from . import v5_adapt_grid as grid
from . import v5_exposure_grid as exposure
from . import v5_study
from . import v5_switch_grid as switch
from .v5_adapt import digest
from .v5_joint_grid import HERE, load, write_new

ARCHIVE = HERE / "results_v5_switch_stress.json.gz"
SPLITS = {"stress": (108, 1)}


def plans(split, i):
    result = exposure.plans("transfer", i)
    for plan in result.values():
        if plan["from"]:
            plan["from"] = (39, 45)[(i // 3) % 2]
    return result


def jobs():
    splits = {**switch.SPLITS, **SPLITS}
    all_jobs = v5_study.make_streams(
        switch.STREAMS,
        splits,
        (grid.ARCHIVE, exposure.LATE, exposure.MEMORY, exposure.ARCHIVE),
    )
    if [j for j in all_jobs if j["split"] != "stress"] != switch.streams():
        raise ValueError("Primary streams changed")
    return [j for j in all_jobs if j["split"] == "stress"]


def design():
    return v5_study.panel_design(
        "v5_switch_stress_v1", jobs(), switch.STREAMS, SPLITS, plans
    )


def verify(data):
    if data["design"] != design() or digest(data["rows"]) != data["rows_sha256"]:
        raise ValueError("Timing panel changed")
    grid.validate(
        data["rows"], data["design"]["jobs"], "stress", splits=SPLITS, schedule=plans
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--import-rows", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    spec = design()
    if args.import_rows:
        batch = load(args.import_rows)
        if batch["design_sha256"] != digest(spec):
            raise ValueError("Unexpected batch design")
        rows = batch["rows"]
    else:
        rows = grid.collect(
            spec["jobs"], "stress", args.workers, splits=SPLITS, schedule=plans
        )
    data = {"design": spec, "rows": rows, "rows_sha256": digest(rows)}
    verify(data)
    write_new(args.archive, data)
