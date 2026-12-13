"""Build the interactive paired comparison and package the weight-free run."""

import argparse
import json
import zipfile
from pathlib import Path

from clausewitz.llm.route_report import read
from research.alignment import analysis, order, retest, transfer
from research.alignment.probe import OUT, transform
from research.alignment.worlds import natural
from research.intervention.publish import picture
from research.selective.analysis import check


def payload(root):
    scores = analysis.report(root)
    base = transfer.report(root)
    check(scores, read(root / "summary.json"))
    check(base, read(root / "transfer.json"))
    historical = retest.report(root)
    check(historical, read(root / "retest.json"))
    check(order.report(root), read(root / "order" / "summary.json"))
    lock = read(root / "selection.json")
    cases = natural(root)
    methods = ["plain", lock["control"], lock["selected"]]
    raw = {}
    for method in methods:
        rows = read(root / "test" / (method + ".json"))["rows"]
        raw[method] = [r["margins"] for r in rows]
    boards = []
    for i in range(0, len(cases), 4):
        seed = cases[i][0][0]
        images = {m: [picture(transform(im, m)) for _, im in cases[i:i+4]] for m in methods}
        boards.append(dict(id=seed, images=images))
    _, samples, _, _, _ = retest.history(lock["selected"])
    earlier = []
    for seed, side in historical["original"]:
        counts = []
        for mode in ("projector", "joint"):
            counts.append(sum([seed, side] not in record["errors"]
                              for name, record in historical["checkpoints"].items()
                              if name.startswith(mode + "/")))
        earlier.append(dict(id=seed, image=picture(samples[seed][side][0]), counts=counts))
    return dict(metrics=scores, base=base, methods=methods, boards=boards,
                raw=raw, earlier=earlier)


def build(root, output, bundle):
    data = payload(root)
    html = Path(__file__).with_name("template.html").read_text()
    output.write_text(html.replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False)))
    if bundle:
        with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(root.rglob("*.json")):
                archive.write(file, Path("alignment") / file.relative_to(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("docs/alignment.html"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    build(args.root, args.output, args.archive)
