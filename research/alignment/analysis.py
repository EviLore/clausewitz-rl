"""Lock the rendering choice on old cases and verify the controls without model weights."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.controls import EXTRA, ROW_TEST, strip_cases
from research.alignment.probe import DEV, OUT, SCREEN, develop, item, predict
from research.alignment.worlds import natural
from research.intervention.skills import PROJECTOR, VLM, signature
from research.roadmap.analysis import ci
from research.selective.analysis import check
from research.selective.learn import model

GUTTERS = {"gap": (32, "pad_x"), "gap64": (64, "wide"), "gap96": (96, "border96")}


def validate(record, cases, variant, columns, *, original=False):
    meta, rows = record["config"], record["rows"]
    if (meta["model"] != VLM.name or meta["variant"] != variant
            or meta["projector"] != (None if original or variant == "base" else PROJECTOR)):
        raise ValueError("Unrecognized checkpoint or rendering")
    right, labels = [], []
    for (key, board), row in zip(cases, rows, strict=True):
        sample = item(board, variant)
        w, h = sample[0].size
        if (row["key"] != key or signature(sample) != row["inputs"] or row["size"] != [w, h]
                or row["grid"] != [1, h//16, w//16] or row["tokens"] != w*h//1024):
            raise ValueError("Unexpected input, panel order or patch grid")
        a, b = row["margins"]
        if not np.isfinite([a, b]).all() or decision([a, b]) != row["choice"]:
            raise ValueError("Inconsistent logits")
        right.append((b-a)/2)
        col = 13-key[1] if variant == "mirror" else key[1]
        labels.append(col >= 7)
    margin = np.asarray(right).reshape(-1, columns)
    labels = np.asarray(labels).reshape(margin.shape)
    correct = (margin > 0) == labels
    return correct.astype(float), margin


def load(root, part, cases, variants):
    cols = 3 if part == "dev" else 4
    result = {}
    for v in variants:
        record = read(root / part / (v + ".json"))
        result[v] = validate(record, cases, v, cols, original=part == "original")
        if part == "dev" and v == "plain":
            with zipfile.ZipFile(DEV) as z:
                earlier = json.loads(z.read("selective/boundary/plain.json"))
            for a, b in zip(record["rows"], earlier["rows"], strict=True):
                if any(a[k] != b[k] for k in ("inputs", "margins", "choice")):
                    raise ValueError("Original result failed to reproduce")
    return result


def choose(scores):
    best = max(GUTTERS, key=lambda k: (scores[k], -GUTTERS[k][0]))
    width, control = GUTTERS[best]
    return dict(totals=scores, selected=best, width=width, control=control)


def selection(root):
    dev = load(root, "dev", develop(), GUTTERS)
    return choose({k: int(a.sum()) for k, (a, _) in dev.items()})


def confirm(root):
    lock = selection(root)
    path = root / "selection.json"
    if path.exists() and read(path) != lock:
        raise ValueError("Locked selection changed")
    write(path, lock)
    print("Selected on development boards", lock, flush=True)
    folder = root / "test"
    folder.mkdir(exist_ok=True)
    cases = natural(root)
    policy, _ = model("projector")
    for variant in ("plain", lock["control"], lock["selected"]):
        predict(policy, cases, folder, variant)


def describe(data):
    results = {}
    for k, (acc, margin) in data.items():
        result = dict(counts=acc.sum(axis=0).astype(int).tolist(),
                      right_log_odds=margin.mean(axis=0).tolist(),
                      all_correct=int(acc.all(axis=1).sum()))
        if acc.shape[1] == 4:
            result["both"] = int(acc[:, 1:3].all(axis=1).sum())
        results[k] = result
    return results


def difference(a, b):
    def interval(values):
        return ci(values.reshape(4, -1))
    d = a - b
    both = np.prod(a[:, 1:3], axis=1) - np.prod(b[:, 1:3], axis=1)
    return dict(columns=[interval(x) for x in d.T], both=interval(both),
                overall=interval(d.mean(axis=1)), gains=(d > 0).sum(axis=0).tolist(),
                losses=(d < 0).sum(axis=0).tolist())


def passes(delta):
    return delta["columns"][2][1] > 0 and all(row[0] >= 0 for row in delta["columns"])


def report(root):
    dev, fresh = develop(), natural(root)
    if {im.tobytes() for _, im in dev} & {im.tobytes() for _, im in fresh}:
        raise ValueError("Duplicate board in confirmation")
    plan = selection(root)
    if plan != read(root / "selection.json"):
        raise ValueError("Different rendering selected")
    chosen, control = plan["selected"], plan["control"]
    comparison = load(root, "dev", dev, SCREEN+EXTRA)
    strips = load(root, "row", strip_cases(), ROW_TEST)
    test = load(root, "test", fresh, ("plain", control, chosen))
    changes = {ref: difference(test[chosen][0], test[ref][0]) for ref in ("plain", control)}
    shifts = (strips["east"][1] - strips["west"][1])
    return dict(dev=describe(comparison), row=describe(strips), test=describe(test),
                shift=shifts.mean(axis=0).tolist(), contrasts=changes,
                recommend=passes(changes["plain"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--confirm", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.confirm:
        confirm(args.root)
    result = report(args.root)
    file = args.root / "summary.json"
    if args.verify:
        check(result, read(file))
    else:
        write(file, result)
    print(result["test"], result["contrasts"], "Recommend", result["recommend"])
