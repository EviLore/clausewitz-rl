"""Extract one public view per decision, keeping early games in their original slots."""

import argparse
import time
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import digest
from research.intervention.vision import render
from research.midgame.games import OUT, SIZES, cases, file, restore, validate
from research.selector.features import DIM, config, encoder


def extract(root, split, follow=False, panel=None):
    started = time.perf_counter()
    process = encoder()
    load_seconds = time.perf_counter()-started
    encode_seconds = 0.
    images, vectors = [], []
    for i, t in enumerate(cases(split) if panel is None else panel, 1):
        path = file(root, t)
        deadline = time.monotonic()+600
        while follow and not path.exists() and time.monotonic() < deadline:
            time.sleep(2)
        record = read(path)
        validate(t, record)
        for row in record["rows"]:
            env = restore(t, row)
            images.append(row.get("image"))
            if env.done:
                vectors.append(np.zeros(DIM+2, dtype=np.float32))
            else:
                board = render(env)
                started = time.perf_counter()
                vectors.append(process(board))
                encode_seconds += time.perf_counter()-started
        if i % 40 == 0:
            print(split, i, flush=True)
    path = root / f"{split}.npy"
    np.save(path, np.stack(vectors))
    write(root / f"{split}.json", dict(config=config(split), digest=digest(path), images=images))
    print("Load seconds", load_seconds, "encoding seconds", encode_seconds,
          "eligible boards", sum(h is not None for h in images))


def load(root, split, panel=None):
    path = root / f"{split}.npy"
    meta = read(root / f"{split}.json")
    if meta["config"] != config(split) or meta["digest"] != digest(path):
        raise ValueError("Feature provenance changed")
    values = np.load(path, allow_pickle=False)
    n = 2*len(cases(split) if panel is None else panel)
    if len(meta["images"]) != n or values.shape != (n, DIM+2) or not np.isfinite(values).all():
        raise ValueError("Invalid features")
    return values, meta["images"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=SIZES)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--follow", action="store_true")
    args = cli.parse_args()
    extract(args.root, args.split, args.follow)
