"""Build the offline, interactive study from checked simulator and model records."""

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import probability_correct, read
from research.intervention.confirm import CONDITIONS, GROUPS, routes
from research.intervention.games import OUT
from research.intervention.learn import outcomes
from research.intervention.skills import dataset
from research.intervention.vision import boards


def picture(image):
    f = io.BytesIO()
    image.save(f, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode("ascii")


def crossings(root):
    folder = root / "confirm"
    summary = read(folder / "summary.json")
    panel = routes()
    choices, confidence, counts = {}, {}, {}
    for condition in CONDITIONS:
        rows = read(folder / f"{condition}_route.json")["rows"]
        if [(r["seed"], r["member"]) for r in rows] != [(s, m) for s in panel for m in (0, 1)]:
            raise ValueError("Unmatched crossing answers")
        picks = np.array([r["choice"] for r in rows]).reshape(16, 4, 2)
        choices[condition] = picks.tolist()
        confidence[condition] = np.array([probability_correct(r) for r in rows]).reshape(16, 4, 2).tolist()
        totals = (picks == [0, 1]).sum(axis=(0, 2)).tolist()
        if totals != [round(32 * summary[condition]["groups"][g][0]) for g in GROUPS]:
            raise ValueError("Crossing counts disagree with the report")
        counts[condition] = totals
    # West and east have exactly the same image. Store one copy for each side and layout.
    images = [[picture(im) for im, _ in pair] for key, pair in panel.items() if key % 2 == 0]
    return dict(counts=counts, choices=choices, confidence=confidence, images=images)


def payload(root):
    q, _ = outcomes(root, "test")
    examples = []
    for (case, _, image), scores in zip(boards(root, "test"), q, strict=True):
        examples.append(dict(id=case.seed, campaign=case.campaign, site=case.site,
                             side=case.side, img=picture(image),
                             scores=scores.reshape(2, 8, 3).mean(axis=1).tolist()))
    keys, items = dataset(root)
    pair = keys["ring"][0]
    ring = [picture(im) for im, _ in items[pair]]
    result = read(root / "summary.json")
    diag = read(root / "diagnostic.json")
    skills = read(root / "skills/summary.json")
    fresh = read(root / "confirm/summary.json")
    monitor = read(root / "confirm/monitor.json")["results"]["sequential"]
    transfer = read(root / "transfer/summary.json")
    effect = result["diagnostics"]
    summaries = {k: {t: round(row[t]["accuracy"][0]*64) for t in ("ring", "route")}
                 for k, row in skills["summary"].items() if "_vs_" not in k}
    if (result["forward"]["replay"]["fractions"] != [0., 0., 1.]
            or len(examples) != 64 or not np.isclose(effect["in_sample_gain"][0], .0517578125)
            or not np.isclose(effect["held_out_gain"][0], .00439453125)):
        raise ValueError("The narrative is specific to the published run")
    cross = crossings(root)
    if (cross["counts"] != dict(initial=[32]*4, sequential=[32, 26, 32, 31],
                                replay=[32]*4, exposure=[32, 20, 32, 32])
            or cross["choices"]["sequential"][0][1][0] != 1
            or not np.isclose(transfer["replay_vs_sequential"]["overall"][0], .0037841796875)):
        raise ValueError("The follow-up results have changed")
    return dict(boards=examples, pair=pair, ring=ring, summary=summaries,
                curve=diag["curve"], crossings=cross, monitor=monitor,
                rings={k: round(fresh[k]["ring"][0]*48) for k in CONDITIONS},
                transfer=transfer)


def build(root, dest):
    page = Path(__file__).with_name("template.html").read_text()
    data = json.dumps(payload(root), separators=(",", ":"), allow_nan=False)
    dest.write_text(page.replace("__RESULTS__", data))


def archive(root, dest):
    """Include the data for offline verification, leaving all learned weights local."""
    files = list(root.rglob("*.json"))
    files += [root / "features" / f"{model}_{split}.npz"
              for model in ("base", "projector") for split in ("train", "test")]
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for file in sorted(files):
            z.write(file, Path("intervention") / file.relative_to(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("docs/intervention.html"))
    parser.add_argument("--archive", type=Path, help="Also create an offline reproduction archive")
    args = parser.parse_args()
    build(args.root, args.output)
    if args.archive:
        archive(args.root, args.archive)
