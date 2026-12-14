"""Generate the interactive credit assignment lab and a deterministic replay archive."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from clausewitz.game import HOLD
from clausewitz.llm.route_report import read
from clausewitz.maps import BOARD_SHAPES
from research.credit.analysis import CROSS, LAST, TEST, summary
from research.credit.diagnose import CONTROLS, FROZEN
from research.credit.learn import N
from research.credit.panel import (
    ARMS,
    DEPTHS,
    OUT,
    PLAYERS,
    SIZES,
    adjust,
    position,
    task,
)
from research.credit.repeat import REPEATS, path
from research.direct.arena import file
from research.direct.policy import cells
from research.transfer.learn import view
from research.transfer.publish import png
from research.value.games import STAGES, means


def label(split, k):
    t = task(split, k)
    return dict(site=BOARD_SHAPES[t["site"]].name, seat=k % 2 + 1, seed=t["seed"])


def board(env, actions):
    return dict(
        cells=cells(env),
        hold=actions.index(HOLD) if HOLD in actions else -1,
        image=png(view(env, "guided")),
    )


def case(root, k, fit):
    row, env = position(root, "test", k)
    paths = {
        n: read(file(root / "paths", n, k))["path"] for n in ("guided", LAST, "calibrated", "disabled")
    }
    picks = [row["actions"].index(p["moves"][0]) for p in paths.values()]
    v = paths[LAST]["choices"][0]["values"]
    outcomes = [[g["score"] for g in read(file(root / "endings", n, k))] for n in CROSS]
    return dict(
        **label("test", k),
        **board(env, row["actions"]),
        picks=picks,
        raw=v,
        calibrated=adjust(v, fit).tolist(),
        observed=means(row["trials"]).tolist(),
        outcomes=outcomes,
        repeats=[
            [
                float(np.mean([g["score"] for g in b["games"]]))
                for b in read(path(root, j, k))["branches"]
            ]
            for j in range(REPEATS)
        ],
    )


def lesson_example(root, k):
    ref = read(file(root, "reference", k))
    if not ref:
        return None
    row, env = position(root, "train", k)
    returns = [
        means([r["games"] for r in read(file(root / arm, "examples", k))]).tolist() for arm in ARMS
    ]
    return dict(
        **label("train", k),
        **board(env, row["actions"]),
        depth=DEPTHS[k // N],
        ids=ref["ids"],
        returns=returns,
    )


def lesson(root, report):
    fit = report["calibration"]["fit"]["coefficients"]
    data = dict(
        report=report,
        stages=STAGES,
        cases=[case(root, k, fit) for k in TEST],
        examples=[e for k in range(SIZES["train"]) if (e := lesson_example(root, k))],
        games=[label("arena", k) for k in range(SIZES["arena"])],
    )
    return "const credit = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"


def files(root):
    yield root / "calibration.json"
    yield root / "summary.json"
    for k in TEST:
        yield file(root, "test", k)
        for j in range(REPEATS):
            yield path(root, j, k)
        for name in (*FROZEN, *CONTROLS):
            for group in ("paths", "endings"):
                yield file(root / group, name, k)
    for k in range(SIZES["train"]):
        yield file(root, "train", k)
        yield file(root, "reference", k)
        for arm in ARMS:
            yield file(root / arm, "examples", k)
    for arm in ARMS:
        yield root / arm / "lock.json"
        yield root / arm / "steps.json"
    for name in PLAYERS:
        for k in range(SIZES["arena"]):
            yield file(root / "matches", name, k)


def publish(root, dest):
    report = summary(root)
    if report != read(root / "summary.json"):
        raise ValueError("Stale report")
    js = dest / "docs/data/credit.js"
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(lesson(root, report))
    path = dest / "research/data/credit.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as z:
        for f in files(root):
            z.writestr(
                ZipInfo("credit/" + f.relative_to(root).as_posix()),
                f.read_bytes(),
                compress_type=ZIP_DEFLATED,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--dest", type=Path, default=Path("."))
    args = cli.parse_args()
    publish(args.root, args.dest)
