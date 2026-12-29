"""Freeze ordinary and enriched corrections before collecting transfer games."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from . import v5_study
from . import v5_switch_grid as grid
from .v5_adapt import digest
from .v5_joint_grid import points
from .v5_switch_fit import fit


def inputs(rows, names):
    games = [r["branches"][k] for r in rows for k in names]
    x = np.array([g["history"] for g in games], dtype=np.float64)
    ridge, farm = (
        np.array([points(g[k]) for g in games]).reshape(len(rows), -1)
        for k in ("ridge", "farm")
    )
    return x, ridge, farm


def train(rows, seed):
    key = next(k for k, s in grid.FITS.items() if s == seed)
    x, ridge, farm = inputs(rows, grid.TRAIN)
    models = fit(grid.bases()[key], x, (farm - ridge).ravel(), seed)
    return {"models": models, "games_sha256": digest(rows)}


verify = partial(v5_study.verify, grid=grid, trainer=train)
run = partial(v5_study.run, grid=grid, trainer=train)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--archive", type=Path, default=grid.ARCHIVE)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    run(args.folder, args.archive, args.workers)
