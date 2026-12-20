"""Freeze two independently fitted selectors before creating the transfer panel."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .v5_adapt_fit import fit_models
from .v5_adapt_grid import (
    ARCHIVE,
    FIELDS,
    FITS,
    NAMES,
    SPLITS,
    collect,
    digests,
    plans,
    streams,
    validate,
)
from .v5_joint_grid import load, packed, points, write_new

SCHEMA = "v5_adapt_v1"


def digest(data):
    return hashlib.sha256(packed(data)).hexdigest()


def design(jobs):
    return {
        "schema": SCHEMA,
        "source": digests(),
        "fields": list(FIELDS),
        "jobs": jobs,
        "plans": {k: [plans(k, i) for i in range(n)] for k, (n, _) in SPLITS.items()},
    }


def branches(rows):
    return [r["branches"][name] for r in rows for name in NAMES]


def inputs(rows):
    return np.asarray([r["history"] for r in branches(rows)], dtype=np.float64)


def train(rows, seed, *, fitter=fit_models):
    y = np.array([points(b["farm"]) - points(b["ridge"]) for b in branches(rows)])
    x = inputs(rows)
    groups = np.arange(len(y)) // len(NAMES)
    models = fitter(x, y, groups, seed)
    return {"models": models, "fixed": "farm" if y.sum() > 0 else "ridge", "games_sha256": digest(rows)}


def freeze(folder, jobs):
    signature = design(jobs)
    frozen = {"design": signature, "torch_version": str(torch.__version__), "fits": {}}
    training = {}
    for split, seed in FITS.items():
        data = load(folder / (split + ".gz"))
        if data["source"] != signature["source"]:
            raise ValueError("Simulation files differ from training panel")
        validate(data["rows"], jobs, split)
        training[split] = data["rows"]
    for split, seed in FITS.items():
        frozen["fits"][split] = train(training[split], seed)
        print("Completed fit", split, flush=True)
    return training, frozen


def run(folder, archive, workers):
    if archive.exists():
        raise FileExistsError(archive)
    jobs = streams()
    path = folder / "selectors.gz"
    training, frozen = freeze(folder, jobs)
    if path.exists():
        if load(path) != frozen:
            raise ValueError("Stored selectors differ from refit")
    else:
        write_new(path, frozen)
    fingerprint = digest(frozen)
    print("Frozen before transfer", fingerprint, flush=True)
    test = collect(jobs, "transfer", workers)
    if load(path) != frozen or frozen["design"] != design(jobs):
        raise ValueError("Selection or evaluation inputs changed")
    data = {"training": training, "frozen": frozen, "frozen_sha256": fingerprint, "transfer": test}
    write_new(archive, data)
    print("Archived", len(test), "transfer draws", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    run(args.folder, args.archive, args.workers)
