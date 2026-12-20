"""Choose the memory window on training games and commit to all estimators before transfer."""

import argparse
from pathlib import Path

import torch

from . import v5_memory_grid as grid
from .v5_adapt import digest, train
from .v5_joint_grid import load, write_new
from .v5_memory_fit import fit_models


def freeze(folder, jobs):
    design = grid.design(jobs)
    frozen = {"design": design, "torch_version": str(torch.__version__), "fits": {}}
    training = {}
    for k, seed in grid.FITS.items():
        data = load(folder / (k + ".gz"))
        if data["design_sha256"] != digest(design):
            raise ValueError("Training panel uses a different design")
        rows = training[k] = data["rows"]
        grid.validate(rows, jobs, k)
        fit = frozen["fits"][k] = train(rows, seed, fitter=fit_models)
        print("Selected window", k, fit["models"]["window"]["length"], flush=True)
    return training, frozen


def verify(data, refit=False):
    frozen = data["frozen"]
    jobs = grid.streams()
    if (
        data["frozen_sha256"] != digest(frozen)
        or frozen["design"] != grid.design(jobs)
        or set(frozen["fits"]) != set(grid.FITS)
        or set(data["training"]) != set(grid.FITS)
    ):
        raise ValueError("Memory study inputs or fitted selectors differ")
    for k, seed in grid.FITS.items():
        rows, fit = data["training"][k], frozen["fits"][k]
        grid.validate(rows, jobs, k)
        if digest(rows) != fit["games_sha256"] or fit["models"]["metadata"]["seed"] != seed:
            raise ValueError("Wrong training panel")
        if refit and train(rows, seed, fitter=fit_models) != fit:
            raise ValueError(f"Window selection or parameters differ for {k}")
    if digest(data["transfer"]) != data["transfer_sha256"]:
        raise ValueError("Transfer records changed")
    grid.validate(data["transfer"], jobs, "transfer")


def run(folder, archive, workers):
    if archive.exists():
        raise FileExistsError(archive)
    jobs = grid.streams()
    training, frozen = freeze(folder, jobs)
    path = folder / "selectors.gz"
    if not path.exists():
        write_new(path, frozen)
    if load(path) != frozen:
        raise ValueError("Stored selectors differ from refit")
    signature = digest(frozen)
    print("Frozen before transfer", signature, flush=True)
    rows = grid.collect(jobs, "transfer", workers)
    if load(path) != frozen or frozen["design"] != grid.design(grid.streams()):
        raise ValueError("Frozen inputs changed")
    write_new(
        archive,
        {
            "training": training,
            "frozen": frozen,
            "frozen_sha256": signature,
            "transfer": rows,
            "transfer_sha256": digest(rows),
        },
    )
    print("Archived", len(rows), "transfer openings", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--archive", type=Path, default=grid.ARCHIVE)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    run(args.folder, args.archive, args.workers)
