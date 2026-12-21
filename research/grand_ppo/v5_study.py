"""Freeze paired Waterloo study models before playing fresh games, then verify the archive."""

import hashlib
import json
import subprocess

import torch

from . import v5_adapt_grid as campaign
from .v5_adapt import digest
from .v5_joint_grid import load, packed, write_new


def make_streams(script, splits, archives):
    prior = [j for path in archives for j in load(path)["frozen"]["design"]["jobs"]]
    panels = {k: {"n": n, "draws": draws} for k, (n, draws) in splits.items()}
    jobs = json.loads(
        subprocess.check_output(["node", str(script)], input=packed({"prior": prior, "panels": panels}))
    )
    campaign.check_streams(jobs, splits)
    old = {j[k] for j in prior for k in ("seed", "futureSeed")}
    if any(j[k] in old for j in jobs for k in ("seed", "futureSeed")):
        raise ValueError("Experiment overlaps a previous panel")
    return jobs


def panel_design(schema, jobs, script, splits, schedule):
    return {
        "schema": schema,
        "source": {**campaign.digests(), script.name: hashlib.sha256(script.read_bytes()).hexdigest()},
        "fields": list(campaign.FIELDS),
        "jobs": jobs,
        "plans": {k: [schedule(k, i) for i in range(n)] for k, (n, _) in splits.items()},
    }


def training_panels(folder, workers, jobs, fits, design, collect):
    folder.mkdir(parents=True, exist_ok=True)
    signature = digest(design(jobs))
    for k in fits:
        path = folder / (k + ".gz")
        if path.exists():
            raise FileExistsError(path)
        rows = collect(jobs, k, workers)
        if digest(design(jobs)) != signature:
            raise ValueError("Simulation inputs changed")
        write_new(path, {"design_sha256": signature, "rows": rows})
        print("Completed training panel", k, len(rows), flush=True)


def freeze(folder, jobs, *, grid, trainer):
    design = grid.design(jobs)
    frozen = {"design": design, "torch_version": str(torch.__version__), "fits": {}}
    training = {}
    for k, seed in grid.FITS.items():
        data = load(folder / (k + ".gz"))
        if data["design_sha256"] != digest(design):
            raise ValueError("Training panel uses a different design")
        rows = training[k] = data["rows"]
        grid.validate(rows, jobs, k)
        frozen["fits"][k] = trainer(rows, seed)
        print("Completed fit", k, flush=True)
    return training, frozen


def verify(data, refit=False, *, grid, trainer):
    frozen = data["frozen"]
    jobs = grid.streams()
    if (
        data["frozen_sha256"] != digest(frozen)
        or frozen["design"] != grid.design(jobs)
        or set(frozen["fits"]) != set(grid.FITS)
        or set(data["training"]) != set(grid.FITS)
    ):
        raise ValueError("Study inputs or fitted selectors differ")
    for k, seed in grid.FITS.items():
        rows, fit = data["training"][k], frozen["fits"][k]
        grid.validate(rows, jobs, k)
        if digest(rows) != fit["games_sha256"] or fit["models"]["metadata"]["seed"] != seed:
            raise ValueError("Wrong training panel")
        if refit and trainer(rows, seed) != fit:
            raise ValueError(f"Fitted parameters differ for {k}")
    if digest(data["transfer"]) != data["transfer_sha256"]:
        raise ValueError("Transfer records changed")
    grid.validate(data["transfer"], jobs, "transfer")


def run(folder, archive, workers, *, grid, trainer):
    if archive.exists():
        raise FileExistsError(archive)
    jobs = grid.streams()
    training, frozen = freeze(folder, jobs, grid=grid, trainer=trainer)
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
