"""Build a standalone interactive board viewer and an allowlisted weight-free archive."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from research.intervention.analysis import check
from research.intervention.games import Case, restore_world
from research.intervention.publish import picture
from research.intervention.vision import render
from research.relearn.analysis import comparisons
from research.relearn.blend import MIXES
from research.relearn.games import OUT
from research.relearn.learn import ARMS, STEPS, right
from research.relearn.score import METHODS


def files():
    yield from ("config.json", "reference.json", "lock.json", "blend/lock.json",
                "summary.json", "readout.json", "readout-lock.json")
    for name in ARMS:
        for step in STEPS:
            yield f"{name}/{step}.json"
    for pct in MIXES:
        yield f"blend/{pct}.json"
    for name in METHODS:
        yield f"test/{name}.json"
    yield "replica/readout.json"
    yield "replica/test/start.json"
    yield "replica/test/ce.json"
    for i in range(128):
        yield f"games/{i:03d}.json"
        yield f"replica/games/{i:03d}.json"


def payload(root):
    summary = read(root / "summary.json")
    scores = {}
    retained = {}
    for name in METHODS:
        log = read(root / "test" / f"{name}.json")
        scores[name] = right(log["rows"])
        if name != "gap":
            retained[name] = sum(r["choice"] == r["member"] for r in log["crossings"])
    scores["cutoff"] = scores["start"]-read(root / "lock.json")["cutoff"]
    scores["readout"] = np.array([r["scores"][1]-r["scores"][0]
                                  for r in read(root / "readout.json")["rows"]])
    retained["cutoff"] = retained["gap"] = retained["readout"] = retained["start"]
    boards, runs = [], []
    for i in range(128):
        game = read(root / "games" / f"{i:03d}.json")
        last = game["attempts"][-1]
        t = Case(**last["case"])
        env = restore_world(t, last["history"])
        col = env.active_unit().pos % 12+1
        if col != 5+i%4:
            raise ValueError("Wrong board")
        decisions = {k: int(v[i] > 0) for k, v in scores.items()}
        results = [[branch["score"] for branch in draw] for draw in game["runs"]]
        boards.append(dict(id=i, column=col, site=t.site, campaign=t.campaign, seat=t.side,
                           image=picture(render(env)), picks=decisions, results=results))
        runs.append(game["runs"])
    actual = comparisons(scores, retained, runs)
    check(actual, {k: summary[k] for k in actual})
    return dict(**actual, boards=boards, replica=summary["replica"])


def build(root, dest, archive):
    data = json.dumps(payload(root), allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("template.html").read_text()
    dest.write_text(template.replace("__DATA__", data))
    if archive:
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
            for filename in files():
                bundle.write(root / filename, "relearn/"+filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("docs/relearn.html"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    build(args.root, args.output, args.archive)
