"""Separate timing and selector controls at a historically fragile checkpoint."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.games import OUT as PREVIOUS
from research.intervention.skills import (
    PROJECTOR, dataset as prior_data, digest, evaluate as infer, schedule, signature,
)
from research.selective.analysis import check, evaluate, summarize, verify_steps
from research.selective.learn import load_base, model, run
from research.selective.panel import METHODS, OUT, dataset
from research.selective.retrieve import margins, rank, selectors

SEED = 74
HISTORY = ("exposure", "replay")
ARMS = (*HISTORY, "late", "reset", *METHODS[1:])
ARCHIVE = Path("research/data/intervention.zip")


def history():
    with zipfile.ZipFile(ARCHIVE) as archive:
        def prior(file):
            return json.loads(archive.read("intervention/skills/" + file + ".json"))
        keys = prior("config")["keys"]
        parents = {name: prior(name + "/done")["checkpoint"] for name in HISTORY}
        for name in HISTORY:
            actual = [s["seed"] for s in prior(name + "/history")]
            plan = [k for group in schedule(name, keys) for k in group]
            if plan != actual:
                raise ValueError("Unexpected prior schedule")
        return keys, parents, prior("reference")


def plans(keys):
    interleaved = [k for group in schedule("replay", keys) for k in group]
    first = [k for group in schedule("exposure", keys) for k in group]
    if [s for s in interleaved if s in keys["new"]] != first:
        raise ValueError("Training exposure differs")
    return first + keys["old"]


def old_model(name, parents):
    import mlx.core as mx

    file = PREVIOUS / "skills" / name / "stage4.safetensors"
    if digest(file) != parents[name]:
        raise ValueError("Unexpected historical weights")
    return mx.load(str(file)), parents[name]


def train(root):
    folder = root / "stress"
    folder.mkdir(exist_ok=True)
    keys, parents, refs = history()
    prior_keys, prior = prior_data(PREVIOUS)
    if keys != prior_keys:
        raise ValueError("Original ring stream changed")
    _, items = dataset(root)
    for key in set(items) & set(prior):
        if list(map(signature, items[key])) != list(map(signature, prior[key])):
            raise ValueError("Rehearsal examples differ")
    policy, initial = model("projector")
    params, sha = old_model("exposure", parents)
    rows = read(root / "projector/reference.json")
    lock = folder / "retrieval.json"
    if not lock.exists():
        write(lock, rank(policy, initial, items, margins(rows), {SEED: (params, sha)}))
    record = read(lock)["streams"][str(SEED)]
    if record["parent"] != sha or record["plans"] != selectors(SEED, margins(rows), record["scores"]):
        raise ValueError("Changed selector choices")
    run(policy, initial, folder / "late", plans(keys), prior, refs, PROJECTOR,
        prefix=(12, params, sha))
    run(policy, params, folder / "reset", keys["old"], prior, refs, sha)
    for name, plan in record["plans"].items():
        run(policy, params, folder / name, plan, items, rows, sha)
    hashes = audit(root)
    write(folder / "lock.json", hashes)
    held, examples = dataset(root, held=True)
    for name in ARMS:
        dest = folder / name
        dest.mkdir(exist_ok=True)
        weights, sha = old_model(name, parents) if name in HISTORY else load_base(dest)
        restore(policy.model, weights)
        for task, ids in held.items():
            out = dest / (task + ".json")
            if not out.exists():
                write(out, dict(hash=sha, rows=infer(policy, ids, examples)))
            print(name, task, flush=True)


def audit(root):
    folder = root / "stress"
    keys, parents, _ = history()
    sha = parents["exposure"]
    hashes = dict(parents)
    hashes["late"] = verify_steps(folder / "late", PROJECTOR, plans(keys), "projector",
                                  dict(steps=12, hash=sha))
    hashes["reset"] = verify_steps(folder / "reset", sha, keys["old"], "projector")
    ref = margins(read(root / "projector/reference.json"))
    record = read(folder / "retrieval.json")
    if record["members"] != np.abs(ref).argmin(axis=1).tolist():
        raise ValueError("Wrong reference members")
    selected = record["streams"][str(SEED)]
    matches = selectors(SEED, ref, selected["scores"])
    if selected["parent"] != sha or selected["plans"] != matches:
        raise ValueError("Wrong stress selector")
    for name, plan in matches.items():
        hashes[name] = verify_steps(folder / name, sha, plan, "projector")
    return hashes


def report(root):
    folder = root / "stress"
    hashes = audit(root)
    if hashes != read(folder / "lock.json"):
        raise ValueError("Changed stress checkpoints")
    keys, items = dataset(root, held=True)
    result = {}
    for name in ARMS:
        arrays = evaluate(folder / name, hashes[name], keys, items)
        result[name] = summarize({k: v[None] for k, v in arrays.items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        train(args.root)
    result = report(args.root)
    dest = args.root / "stress/summary.json"
    if args.verify:
        check(result, read(dest))
    else:
        write(dest, result)
    for name, row in result.items():
        print(name, row["route"]["accuracy"][0], row["ring"]["accuracy"][0])
