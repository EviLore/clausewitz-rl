"""Verify, replay and optionally refit the Waterloo clock controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .v5_clock import (
    ADAPTER,
    ARCHIVE,
    FITS,
    GRID,
    INPUTS,
    LIMIT,
    PANEL,
    TERMINAL,
    check_demos,
    examples,
    fit,
    policies,
    teacher_plan,
)
from .v5_joint_grid import OPPONENTS, load, margin, packed, points, validate_result
from .v5_joint_report import effect


def validate_models(training, refit):
    demos, model = training["demos"], training["model"]
    vocab, turns, labels = examples(demos)
    active = labels != vocab.index([])
    if (
        model["vocab"] != vocab
        or model["labels"] != len(turns)
        or model["active_labels"] != int(active.sum())
        or set(model["fits"]) != {f"{k}_{s}" for k in INPUTS for s in FITS}
    ):
        raise ValueError("Different training set or missing fits")
    for row in model["fits"].values():
        ids = row["choices"]
        if len(ids) != LIMIT or any(type(i) is not int or i < 0 or i >= len(vocab) for i in ids):
            raise ValueError("Invalid bundle prediction")
        correct = torch.tensor(ids)[turns] == labels
        if int(correct.sum()) != row["correct"] or int(correct[active].sum()) != row["active_correct"]:
            raise ValueError("Incorrect training accuracy")
    if refit:
        torch.set_num_threads(1)
        if fit(demos) != model:
            raise ValueError("Refit disagrees with frozen schedules")


def verify(data, refit=False):
    t = data["training"]
    if hashlib.sha256(packed(t)).hexdigest() != data["training_sha256"]:
        raise ValueError("Frozen policy hash mismatch")
    source = load(GRID)
    if (
        t["adapter"] != hashlib.sha256(ADAPTER.read_bytes()).hexdigest()
        or t["teacher"] != teacher_plan(source)
        or source["choices_sha256"] != t["grid"]
    ):
        raise ValueError("Unexpected adapter or teacher")
    check_demos(source, t["teacher"], t["demos"])
    validate_models(t, refit)
    cases, aliases = policies(t["teacher"], t["model"])
    if data["aliases"] != aliases or set(cases) != set(data["games"]):
        raise ValueError("Missing or mislabeled schedules")
    for key, case in cases.items():
        rows = data["games"][key]
        if [(g["opponent"], g["seed"]) for g in rows] != [(o, s) for o in OPPONENTS for s in PANEL]:
            raise ValueError("Incomplete or unpaired games")
        for g in rows:
            validate_result(g)
            if not (
                1 <= g["turns"] <= LIMIT and 0 <= g["issued"] <= 4 * g["turns"] and g["skipped"] >= 0
            ):
                raise ValueError("Invalid execution budget")
            if key == "teacher":
                if g["skipped"]:
                    raise ValueError("Unexpected teacher filter")
            elif g["issued"] + g["skipped"] != sum(map(len, case["schedule"][: g["turns"]])):
                raise ValueError("Incorrect scheduled order count")


def summary(rows, teacher):
    pairs = list(zip(rows, teacher, strict=True))
    return {
        "wdl": [sum(g["winner"] == k for g in rows) for k in (0, -1, 1)],
        "score": sum(map(points, rows)) / len(rows),
        "paired_vs_teacher": effect(np.array([[points(g) - points(ref) for g, ref in pairs]])),
        "margin": sum(map(margin, rows)) / len(rows),
        "collapsed": sum(not g["standing"] for g in rows),
        "issued": sum(g["issued"] for g in rows),
        "skipped": sum(g["skipped"] for g in rows),
        "matching_endings": sum(all(g[k] == ref[k] for k in TERMINAL) for g, ref in pairs),
    }


def report(data, refit=False):
    verify(data, refit)
    t = data["training"]
    model = t["model"]
    output = {
        "demonstrations": len(t["demos"]),
        "labels": model["labels"],
        "nonempty": model["active_labels"],
        "vocabulary": len(model["vocab"]),
        "distinct_schedules": len(data["games"]) - 1,
        "evaluation_games": sum(map(len, data["games"].values())),
        "evaluation_turns": sum(g["turns"] for rows in data["games"].values() for g in rows),
        "policies": {},
    }
    for name, key in {"teacher": "teacher", **data["aliases"]}.items():
        out = output["policies"][name] = {}
        if name != "teacher":
            row = model["fits"][name]
            out.update(correct=row["correct"], active_correct=row["active_correct"], schedule=key)
        for opponent in OPPONENTS:
            games = [g for g in data["games"][key] if g["opponent"] == opponent]
            teacher = [g for g in data["games"]["teacher"] if g["opponent"] == opponent]
            out[opponent] = summary(games, teacher)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", default=ARCHIVE, type=Path)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    print(json.dumps(report(load(args.archive), args.refit), indent=2, allow_nan=False))
