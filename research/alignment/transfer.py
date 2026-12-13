"""Disentangle an input effect from replacing the crossing-trained projector."""

import argparse
from pathlib import Path

from clausewitz.llm.choice_probe import ChoiceModel
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.analysis import describe, difference, load, selection
from research.alignment.probe import OUT, VLM, predict
from research.alignment.worlds import natural
from research.selective.analysis import check


def report(root, infer=False):
    plan = selection(root)
    if plan != read(root / "selection.json"):
        raise ValueError("Unexpected rendering lock")
    chosen = plan["selected"]
    variants = ("plain", chosen)
    fresh = natural(root)
    if infer:
        folder = root / "original"
        folder.mkdir(exist_ok=True)
        policy = ChoiceModel(str(VLM))
        for v in variants:
            predict(policy, fresh, folder, v, original=True)
    a = load(root, "original", fresh, variants)
    b = load(root, "test", fresh, variants)
    return dict(original=describe(a), trained=describe(b),
                trained_minus_original={k: difference(b[k][0], a[k][0]) for k in variants},
                original_gutter_effect=difference(a[chosen][0], a["plain"][0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.root, infer=not args.verify)
    file = args.root / "transfer.json"
    if args.verify:
        check(result, read(file))
    else:
        write(file, result)
    print(result["original"])
