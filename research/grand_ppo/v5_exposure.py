"""Fit paired Waterloo policies with and without last-minute withdrawals."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from . import v5_exposure_grid as grid
from . import v5_study
from .v5_adapt import digest
from .v5_exposure_fit import fit_models
from .v5_joint_grid import points


def train(rows, seed):
    models = {"metadata": {"seed": seed}}
    for curriculum in grid.CURRICULA:
        cases = [g for row in rows for g in grid.training_branches(row, curriculum)]
        x = np.array([g["history"] for g in cases], dtype=np.float64)
        y = np.array([points(g["farm"]) - points(g["ridge"]) for g in cases])
        models[curriculum] = fit_models(x, y, seed)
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
