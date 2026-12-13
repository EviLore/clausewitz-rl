"""Revisit the original 32 questions at all 30 trained checkpoints with the locked gutter."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.analysis import selection
from research.alignment.probe import DEV, OUT, item
from research.intervention.retention import validate
from research.intervention.skills import PROJECTOR, evaluate
from research.selective.learn import load_base, model
from research.selective.panel import METHODS, MODES, SEEDS, dataset
from research.selective.panel import OUT as SELECTIVE


def history(variant):
    with zipfile.ZipFile(DEV) as archive, tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "worlds.json").write_bytes(archive.read("selective/worlds.json"))
        keys, raw = dataset(path, held=True)
        seeds = keys["ring"]
        samples = {s: [item(im, variant) for im, _ in raw[s]] for s in seeds}
        lock = json.loads(archive.read("selective/lock.json"))
        names = [f"{m}/{s}/{r}" for m in MODES for s in SEEDS for r in METHODS]
        if set(lock) != set(names) or len(set(lock.values())) != len(names):
            raise ValueError("Changed historical checkpoint set")
        errors = {}
        for name in ["projector"] + names:
            data = json.loads(archive.read(f"selective/{name}/ring.json"))
            if data["hash"] != lock.get(name, PROJECTOR):
                raise ValueError("Historical checkpoint mismatch")
            validate(data["rows"], seeds, raw)
            errors[name] = mistakes(data["rows"])
    common = set.intersection(*errors.values())
    if len(common) != 5 or common != errors["projector"]:
        raise ValueError("Original errors changed")
    return seeds, samples, lock, errors, common


def mistakes(rows):
    return {(r["seed"], r["member"]) for r in rows if r["choice"] != r["member"]}


def infer(root, source, seeds, samples, lock):
    for mode in MODES:
        policy, _ = model(mode)
        for name, target in lock.items():
            if not name.startswith(mode + "/"):
                continue
            dest = root / "retest" / name / "ring.json"
            if dest.exists():
                continue
            weights, sha = load_base(source / name)
            if sha != target:
                raise ValueError("Local weights differ from the archived checkpoint")
            restore(policy.model, weights)
            rows = evaluate(policy, seeds, samples)
            dest.parent.mkdir(parents=True, exist_ok=True)
            write(dest, dict(hash=sha, versions=runtime_versions(), rows=rows))
            print(name, len(mistakes(rows)), "errors", flush=True)
        del policy


def report(root, source=None):
    plan = selection(root)
    if read(root / "selection.json") != plan:
        raise ValueError("Selection changed")
    seeds, samples, lock, errors, common = history(plan["selected"])
    if source is not None:
        infer(root, source, seeds, samples, lock)
    results = {}
    for name, target in lock.items():
        record = read(root / "retest" / name / "ring.json")
        if record["hash"] != target:
            raise ValueError("Wrong historical checkpoint")
        validate(record["rows"], seeds, samples)
        remaining = mistakes(record["rows"])
        results[name] = dict(before=32-len(errors[name]), after=32-len(remaining),
                             corrected=len(common-remaining), lost=len(remaining-errors[name]),
                             errors=[list(k) for k in sorted(remaining)])
    return dict(original=[list(k) for k in sorted(common)], checkpoints=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=SELECTIVE)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.root, None if args.verify else args.source)
    file = args.root / "retest.json"
    if args.verify:
        if result != read(file):
            raise ValueError("Historical retest mismatch")
    else:
        write(file, result)
    print(result)
