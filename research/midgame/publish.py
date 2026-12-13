"""Build an offline viewer and archive from a locked mid-game run."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from research.intervention.publish import picture
from research.intervention.vision import render
from research.midgame.analysis import decisions
from research.midgame.games import OUT, SITES, SIZES, cases, file, restore
from research.midgame.learn import METHODS, dataset, weights
from research.midgame.orders import DEST, validate
from research.selector.learn import ORDERS, SEEDS


def payload(root):
    x, scores, legal, _ = dataset(root, "test")
    models = weights(root)
    summary = read(root / "summary.json")
    votes = {}
    for way in ORDERS:
        votes[way] = {}
        for method in METHODS:
            actions = decisions(models, way, method, x, legal)
            count = actions.sum(axis=0)
            q = scores.mean(axis=1)
            matrix = (q[:, 0]+count/len(SEEDS)*(q[:, 1]-q[:, 0])).reshape(4, 4, -1).mean(axis=2)
            ref = summary["orders"][way]["methods"][method]
            np.testing.assert_allclose(matrix, ref["scores"], atol=1e-12)
            votes[way][method] = count.tolist()
    rows = []
    for i, t in enumerate(cases("test")):
        for s, row in enumerate(read(file(root, t))["rows"]):
            env = restore(t, row)
            position = None if env.done else picture(render(env))
            rows.append(dict(seed=t["seed"], site=t["site"], seat=s, campaign=t["campaign"],
                             image=position, results=scores[2*i+s].tolist() if position else None,
                             early=row.get("early"), moves=len(row["prefix"])))
    curricula = read(DEST)
    validate(curricula, summary)
    return dict(summary=summary, votes=votes, rows=rows, sites=list(SITES), per=SIZES["test"],
                curricula=curricula)


def sources(root):
    for name in ("lock.json", "summary.json", "policies.npz"):
        yield root / name
    for split in SIZES:
        yield root / f"{split}.json"
        yield root / f"{split}.npy"
        for t in cases(split):
            yield file(root, t)


def publish(root, output, archive):
    template = Path(__file__).with_name("template.html").read_text()
    records = json.dumps(payload(root), allow_nan=False, separators=(",", ":"))
    output.write_text(template.replace("__DATA__", records))
    if archive:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sources(root):
                z.write(path, Path("midgame") / path.relative_to(root))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--output", type=Path, default=Path("docs/midgame.html"))
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    publish(args.root, args.output, args.archive)
