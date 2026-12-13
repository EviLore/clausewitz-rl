"""Build the interactive replay explorer and a weight-free CPU verification bundle."""

import argparse
import json
import zipfile
from pathlib import Path

from clausewitz.llm.route_report import read
from research.intervention.publish import picture
from research.selective import boundary, stress
from research.selective.analysis import report
from research.selective.panel import METHODS, MODES, OUT, POOL, SEEDS
from research.selective.retrieve import margins


def followups(root):
    folder = root / "boundary"
    items = boundary.panel(folder)
    positional = boundary.report(folder, items)
    historical = stress.report(root)
    if (positional != read(folder / "summary.json")
            or historical != read(root / "stress/summary.json")):
        raise ValueError("Changed follow-up results")
    examples = {}
    for style, cases in items.items():
        rows = read(folder / f"{style}.json")["rows"]
        examples[style] = [dict(id=k, pictures=[picture(img) for img, _ in pair],
                                choices=[r["choice"] for r in rows[3*i:3*i+3]])
                           for i, (k, pair) in enumerate(cases.items())]
    return dict(positions=positional, examples=examples, timing=historical)


def payload(root, result):
    samples = {}
    for mode in MODES:
        before = margins(read(root / mode / "reference.json"))
        lock = read(root / mode / "retrieval.json")
        samples[mode] = {}
        for seed in map(str, SEEDS):
            plan = lock["streams"][seed]
            diag = result[mode]["diagnostic"][seed]
            records = []
            for i, t in enumerate(POOL):
                member = lock["members"][i]
                records.append(dict(id=t.seed, campaign=t.theater, side=t.side, flank=t.variant,
                                    member=member, start=float(before[i, member]),
                                    predicted=plan["scores"][i], observed=diag["observed_drop"][i]))
            counts = {}
            for method in METHODS:
                folder = root / mode / seed / method
                counts[method] = {}
                for task in ("ring", "route"):
                    rows = read(folder / (task + ".json"))["rows"]
                    counts[method][task] = sum(r["choice"] == r["member"] for r in rows)
            samples[mode][seed] = dict(records=records, plans=plan["plans"], counts=counts)
    return dict(summary=result, samples=samples, **followups(root))


def build(root, output, archive):
    result = report(root)
    if result != read(root / "summary.json"):
        raise ValueError("Summary changed")
    template = Path(__file__).with_name("template.html").read_text()
    data = json.dumps(payload(root, result), separators=(",", ":"), allow_nan=False)
    output.write_text(template.replace("__DATA__", data))
    if archive:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.rglob("*.json")):
                z.write(f, Path("selective") / f.relative_to(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("docs/selective.html"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    build(args.root, args.output, args.archive)
