"""Freeze a turn-47 cutoff control, then replay the study on disjoint openings."""

import argparse
import json
import subprocess
from pathlib import Path

from . import v5_adapt_grid as grid
from .v5_adapt import branches, digest, inputs
from .v5_adapt_fit import fit_cutoff
from .v5_adapt_report import verify
from .v5_joint_grid import load, packed, points, write_new

ARCHIVE = grid.HERE / "results_v5_late.json.gz"
STREAMS = grid.HERE / "v5_adapt_late_streams.cjs"


def jobs(prior):
    transfer = json.loads(subprocess.check_output(["node", str(STREAMS)], input=packed(prior)))
    original = {j[k] for j in prior for k in ("seed", "futureSeed")}
    if any(j[k] in original for j in transfer for k in ("seed", "futureSeed")):
        raise ValueError("Replication overlaps original panel")
    grid.check_streams([j for j in prior if j["split"] in grid.FITS] + transfer)
    return transfer


def early_models(training):
    result = {}
    for key, seed in grid.FITS.items():
        rows = training[key]
        y = [points(b["farm"]) - points(b["ridge"]) for b in branches(rows)]
        result[key] = fit_cutoff(inputs(rows), y, seed)
    return result


def design(data):
    return {"original_sha256": digest(data), "jobs": jobs(data["frozen"]["design"]["jobs"])}


def run(folder, archive, workers):
    if archive.exists():
        raise FileExistsError(archive)
    folder.mkdir(parents=True, exist_ok=True)
    data = load(grid.ARCHIVE)
    verify(data, refit=True)
    frozen = {"design": design(data), "cutoff": early_models(data["training"])}
    path = folder / "cutoff.gz"
    if not path.exists():
        write_new(path, frozen)
    if load(path) != frozen:
        raise ValueError("Stored cutoff differs from training")
    fingerprint = digest(frozen)
    print("Frozen before replication", fingerprint, flush=True)
    rows = grid.collect(frozen["design"]["jobs"], "transfer", workers)
    if (
        load(path) != frozen
        or frozen["design"] != design(load(grid.ARCHIVE))
        or grid.digests() != data["frozen"]["design"]["source"]
    ):
        raise ValueError("Replication inputs changed")
    write_new(archive, {"frozen": frozen, "frozen_sha256": fingerprint, "transfer": rows})
    print("Archived", len(rows), "replication draws", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    run(args.folder, args.archive, args.workers)
