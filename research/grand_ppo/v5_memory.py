"""Choose the memory window on training games and commit to all estimators before transfer."""

import argparse
from functools import partial
from pathlib import Path

from . import v5_memory_grid as grid
from . import v5_study
from .v5_adapt import train
from .v5_memory_fit import fit_models

trainer = partial(train, fitter=fit_models)
freeze = partial(v5_study.freeze, grid=grid, trainer=trainer)
verify = partial(v5_study.verify, grid=grid, trainer=trainer)
run = partial(v5_study.run, grid=grid, trainer=trainer)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--archive", type=Path, default=grid.ARCHIVE)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    run(args.folder, args.archive, args.workers)
