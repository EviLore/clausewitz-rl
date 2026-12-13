"""Bundle verified match logs, compressed features and the interactive report."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from research.intervention.publish import picture
from research.intervention.vision import render
from research.selector.analysis import predictions, selected
from research.selector.games import OPTIONS, OUT, SITES, SIZES, cases, file, observation
from research.selector.learn import inputs


def panel(root, split):
    primary, name = ("visual", "summary") if split == "test" else ("image", "replication")
    summary = read(root / f"{name}.json")
    x, q, _ = inputs(root, split)
    with np.load(root / "policies.npz", allow_pickle=False) as models:
        actions = predictions(models, x)
    stages = {key: actions[f"forward_{key}"] for key in ("visual", "image")}
    if stages[primary][-1].tolist() != summary["picks"]:
        raise ValueError("Different opening decisions")
    for key, picks in stages.items():
        np.testing.assert_allclose(selected(q, picks[-1]).mean(), summary["levels"][key][0])
    examples = []
    for i, t in enumerate(cases(split)):
        data = read(file(root, t))
        for s, seat in enumerate(data["seats"]):
            j = 2*i+s
            im = render(observation(t, seat))
            examples.append(dict(id=t["seed"], image=picture(im),
                                 choices={k: a[:, j].tolist() for k, a in stages.items()},
                                 results=q[j].tolist(), lengths=[len(r["moves"]) for r in seat["runs"]]))
    counts = {k: np.bincount(a[-1], minlength=len(OPTIONS)).tolist() for k, a in stages.items()}
    return dict(n=SIZES[split], primary=primary, examples=examples, summary=summary,
                counts=counts, retention=read(root / "retention.json")[split])


def payload(root):
    return dict(campaigns=list(THEATER_ORDER), sites=list(SITES), options=list(OPTIONS),
                panels=[panel(root, split) for split in ("test", "replica")])


def archive_files(root):
    for key in ("lock.json", "summary.json", "replication.json", "retention.json", "policies.npz"):
        yield root / key
    for split in SIZES:
        yield root / "features" / f"{split}.npy"
        yield root / "features" / f"{split}.json"
        for t in cases(split):
            yield file(root, t)


def build(root, dest, archive=None):
    template = Path(__file__).with_name("template.html").read_text()
    records = json.dumps(payload(root), allow_nan=False, separators=(",", ":"))
    dest.write_text(template.replace("__DATA__", records))
    if archive is not None:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for src in archive_files(root):
                z.write(src, Path("selector") / src.relative_to(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("docs/selector.html"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    build(args.root, args.output, args.archive)
