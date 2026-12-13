"""Publish the campaign comparison and an inspectable 48-map memory."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from research.intervention.publish import picture
from research.intervention.vision import render
from research.midgame.games import file, restore
from research.priority.games import OUT, PRIOR, audit_path, cases, panel
from research.priority.learn import METHODS, ORDERS, SEEDS, checkpoint, data, signals


def payload(root, previous):
    summary = read(root / "summary.json")
    with np.load(root / "predictions.npz", allow_pickle=False) as saved:
        buffers = saved["buffers"]
    _, scores, _, _, _ = data(previous)
    weights = signals(scores)
    maps = []
    for i, t in enumerate(cases("train")):
        examples = []
        audit = read(audit_path(root, t))
        for s, row in enumerate(read(file(previous, t))["rows"]):
            position = restore(t, row)
            if position.done:
                examples.append(None)
                continue
            pairs = row["pairs"]+audit["rows"][s]
            examples.append(dict(image=picture(render(position)),
                                 returns=[[r["score"] for r in pair] for pair in pairs]))
        maps.append(dict(seed=t["seed"], site=t["site"], weights=weights[:, i].tolist(),
                         examples=examples))
    for i, name in enumerate(METHODS):
        used = buffers[:, i, :, :3, :].ravel()
        np.testing.assert_array_equal(np.bincount(used, minlength=len(maps)),
                                      summary["memory"][name]["counts"])
    if len(maps) != 400 or len(summary["orders"]) != len(ORDERS):
        raise ValueError("Incomplete replay data")
    return dict(summary=summary, maps=maps, methods=list(METHODS), seeds=list(SEEDS),
                buffers=buffers[:, :, :, :3, :].tolist())


def sources(root):
    for name in ("summary.json", "lock.json", "predictions.npz", "test.npy", "test.json"):
        yield root / name
    yield checkpoint(root, 0)
    for t in cases("train"):
        yield audit_path(root, t)
    for t in panel():
        yield file(root, t)


def publish(root, previous, dest, archive):
    template = Path(__file__).with_name("template.html").read_text()
    contents = json.dumps(payload(root, previous), separators=(",", ":"), allow_nan=False)
    dest.write_text(template.replace("__DATA__", contents))
    if archive:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sources(root):
                z.write(path, Path("priority") / path.relative_to(root))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PRIOR)
    cli.add_argument("--output", type=Path, default=Path("docs/priority.html"))
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    publish(args.root, args.previous, args.output, args.archive)
