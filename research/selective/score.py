"""Lock every branch and score all four prompt groups without changing weights."""

import argparse
import time
from pathlib import Path

from clausewitz.llm.route_learning import restore
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import PROJECTOR, evaluate
from research.selective.learn import config, load_base, model
from research.selective.panel import METHODS, MODES, OUT, SEEDS, dataset, identities


def checkpoints(root):
    return {f"{mode}/{seed}/{method}": read(root / mode / str(seed) / method / "done.json")["hash"]
            for mode in MODES for seed in SEEDS for method in METHODS}


def panels(root):
    a, train = dataset(root)
    b, held = dataset(root, held=True)
    ids = [tuple(pair) for pair in identities(train) + identities(held)]
    if (len(set(ids)) != len(ids) or set(train) & set(held)
            or len(a["new"]) != 24 or len(b["ring"]) != 16 or len(b["route"]) != 32):
        raise ValueError("Invalid evaluation split")
    return a, train, b, held


def score(root, mode):
    lock = root / "lock.json"
    expected = checkpoints(root)
    if lock.exists():
        if read(lock) != expected:
            raise ValueError("Branch inputs changed")
    else:
        write(lock, expected)
    a, train, keys, items = panels(root)
    if config(mode, a, train) != read(root / mode / "config.json"):
        raise ValueError("Model identity changed")
    policy, initial = model(mode)
    paths = [k for k in expected if k.startswith(mode+"/")]
    for name in [mode] + paths:
        folder = root / name
        base, sha = ((initial, PROJECTOR) if name == mode else load_base(folder))
        restore(policy.model, base)
        for task, ids in keys.items():
            dest = folder / f"{task}.json"
            if dest.exists():
                if read(dest)["hash"] != sha:
                    raise ValueError("Wrong evaluation checkpoint")
                continue
            start = time.monotonic()
            rows = evaluate(policy, ids, items)
            write(dest, dict(hash=sha, rows=rows, seconds=time.monotonic()-start))
            print(name, task, len(rows), "scored", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--root", type=Path, default=OUT)
    args = parser.parse_args()
    score(args.root, args.mode)
