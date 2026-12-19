"""Compare matched history windows and the per-pair hindsight bound on fresh games."""

import argparse
import json
from pathlib import Path

from . import v5_adapt_grid as grid
from .v5_adapt import digest
from .v5_adapt_late import ARCHIVE, design, early_models
from .v5_adapt_report import summarize, verify
from .v5_joint_grid import load


def report(data, original, refit=False):
    verify(original, refit)
    frozen = data["frozen"]
    if digest(frozen) != data["frozen_sha256"] or frozen["design"] != design(original):
        raise ValueError("Replication or original panel mismatch")
    if refit and early_models(original["training"]) != frozen["cutoff"]:
        raise ValueError("Refitted cutoff differs")
    rows = data["transfer"]
    grid.validate(rows, frozen["design"]["jobs"], "transfer")
    result = summarize(rows, original["frozen"]["fits"], frozen["cutoff"])
    fits = result["fits"].values()
    result["history_beats_cutoff"] = all(
        fit["transfer"]["attackers"]["contrasts"]["history_vs_cutoff"]["ci95"][0] > 0 for fit in fits
    )
    result["history_beats_bound"] = all(
        fit["reversals"]["decisions"]["history"]["vs_shared_ceiling"]["ci95"][0] > 0 for fit in fits
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(report(load(args.archive), load(grid.ARCHIVE), args.refit), indent=2, allow_nan=False)
    )
