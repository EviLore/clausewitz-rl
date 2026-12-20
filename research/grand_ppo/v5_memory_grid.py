"""Generate disjoint training and transfer campaigns for the history-length study."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from . import v5_adapt_grid as grid
from .v5_adapt import digest
from .v5_adapt_late import ARCHIVE as LATE
from .v5_joint_grid import HERE, load, packed, write_new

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
    prior = [j for path in (grid.ARCHIVE, LATE) for j in load(path)["frozen"]["design"]["jobs"]]
    panels = {k: {"n": n, "draws": draws} for k, (n, draws) in SPLITS.items()}
    jobs = json.loads(
        subprocess.check_output(["node", str(STREAMS)], input=packed({"panels": panels, "prior": prior}))
    )
    grid.check_streams(jobs, SPLITS)
    return jobs


def design(jobs):
    return {
        "schema": "v5_memory_v1",
        "source": {**grid.digests(), STREAMS.name: hashlib.sha256(STREAMS.read_bytes()).hexdigest()},
        "fields": list(grid.FIELDS),
        "jobs": jobs,
        "plans": {k: [plans(k, i) for i in range(n)] for k, (n, _) in SPLITS.items()},
    }


def validate(rows, jobs, split):
    grid.validate(rows, jobs, split, splits=SPLITS, schedule=plans)


def collect(jobs, split, workers):
    return grid.collect(jobs, split, workers, splits=SPLITS, schedule=plans)


def train_grid(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = streams()
    signature = digest(design(jobs))
    for k in FITS:
        path = folder / (k + ".gz")
        if path.exists():
            raise FileExistsError(path)
        rows = collect(jobs, k, workers)
        if digest(design(jobs)) != signature:
            raise ValueError("Simulation changed during training")
        write_new(path, {"design_sha256": signature, "rows": rows})
        print("Completed training panel", k, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    train_grid(args.folder, args.workers)
