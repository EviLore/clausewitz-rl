"""Test the post hoc option-order hypothesis on a second, independent board panel."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.analysis import difference, selection, validate
from research.alignment.probe import OUT, predict
from research.alignment.worlds import collect, natural
from research.selective.analysis import check
from research.selective.learn import model

FIRST = 260000


def compare(margins):
    """Compare the two option orders separately and combined, choosing A on a tie."""
    a, b = np.asarray(margins, dtype=float).reshape(-1, 4, 2).transpose(2, 0, 1)
    truth = np.array([False, False, True, True])
    left, right, both = (a < 0) == truth, (b >= 0) == truth, (b > a) == truth
    contrast = difference(left.astype(float), both.astype(float))
    agree = left == right
    return dict(counts={k: v.sum(axis=0).tolist() for k, v in
                        (("left_first", left), ("right_first", right), ("combined", both))},
                disagreements=int((~agree).sum()), errors_agree=int((~both & agree).sum()),
                errors_disagree=int((~both & ~agree).sum()),
                losses=np.argwhere(both & ~left).tolist(), contrast=contrast,
                improves=contrast["overall"][1] > 0 and
                all(x[0] >= 0 for x in contrast["columns"]))


def report(root, infer=False):
    plan = selection(root)
    if read(root / "selection.json") != plan:
        raise ValueError("Gutter changed")
    variant = plan["selected"]
    folder = root / "order"
    panels = {"initial": natural(root), "fresh": natural(folder, FIRST)}
    if {im.tobytes() for _, im in panels["fresh"]} & {im.tobytes() for _, im in panels["initial"]}:
        raise ValueError("Reused order-test image")
    if infer:
        policy, _ = model("projector")
        predict(policy, panels["fresh"], folder, variant)
    result = {}
    for name, location in (("initial", root / "test"), ("fresh", folder)):
        record = read(location / f"{variant}.json")
        validate(record, panels[name], variant, 4)
        summary = compare([r["margins"] for r in record["rows"]])
        summary["losses"] = [panels[name][4*i+j][0] for i, j in summary["losses"]]
        result[name] = summary
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--action", choices=("collect", "replay", "infer", "verify"), required=True)
    args = parser.parse_args()
    folder = args.root / "order"
    if args.action in ("collect", "replay"):
        file = folder / "worlds.json"
        bank = collect(FIRST)
        if args.action == "replay" or file.exists():
            if bank != read(file):
                raise ValueError("Changed order-test worlds")
        else:
            folder.mkdir(exist_ok=True, parents=True)
            write(file, bank)
    else:
        file = folder / "summary.json"
        result = report(args.root, infer=args.action == "infer")
        if args.action == "verify":
            check(result, read(file))
        else:
            write(file, result)
        print(result)
