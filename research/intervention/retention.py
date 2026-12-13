"""Audit visual rehearsal and resample whole counterfactual pairs."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_report import probability_correct, read
from clausewitz.llm.route_study import write
from research.intervention.analysis import check
from research.intervention.games import OUT
from research.intervention.skills import ARMS, PROJECTOR, VLM, dataset, schedule, signature
from research.roadmap.analysis import ci

TASKS = ("ring", "route")
METRICS = ("accuracy", "both", "probability")


def validate(rows, seeds, data):
    if [(r["seed"], r["member"]) for r in rows] != [(s, m) for s in seeds for m in (0, 1)]:
        raise ValueError("Missing or reordered observations")
    for r in rows:
        if signature(data[r["seed"]][r["member"]]) != r["inputs"]:
            raise ValueError("Observation changed")
        if not np.isfinite(r["margins"]).all() or r["choice"] != decision(r["margins"]):
            raise ValueError("Score mismatch")
    correct = np.array([r["choice"] == r["member"] for r in rows]).reshape(-1, 2)
    probability = np.array([probability_correct(r) for r in rows]).reshape(-1, 2)
    return np.stack([correct.mean(axis=1), correct.all(axis=1), probability.mean(axis=1)], axis=1)


def estimates(task, array):
    # Old route set has four pairs per campaign x source, new ring set has eight per campaign.
    groups = 8 if task == "route" else 4
    return {name: ci(array[:, i].reshape(groups, -1)) for i, name in enumerate(METRICS)}


def report(root):
    folder = root / "skills"
    keys, data = dataset(root)
    cfg = read(folder / "config.json")
    if (cfg["keys"] != keys or cfg["model"] != VLM.name or cfg["projector"] != PROJECTOR
            or cfg["beta"] != .10 or cfg["lr"] != 1e-5):
        raise ValueError("Unexpected protocol")
    validate(read(folder / "reference.json"), keys["new"] + keys["old"], data)
    initial = read(folder / "stage0.json")
    full = {"initial": {task: validate(initial[task], keys[task], data) for task in TASKS}}
    stats = {}
    for arm in ARMS:
        path = folder / arm
        history = read(path / "history.json")
        plan = [(i, seed) for i, group in enumerate(schedule(arm, keys), 1) for seed in group]
        if [(s["stage"], s["seed"]) for s in history] != plan:
            raise ValueError("Unexpected rehearsal order")
        if not read(path / "done.json")["reload"]:
            raise ValueError("Missing reload check")
        if not all(np.isfinite([r["kl"], r["loss"], r["expected"], r["norm"]]).all()
                   and np.isclose(r["loss"], .1*r["kl"] - r["expected"], atol=2e-6)
                   for r in history):
            raise ValueError("Invalid training step")
        stats[arm] = dict(steps=len(history), kl=float(np.mean([h["kl"] for h in history])),
                          probe={task: [full["initial"][task][::4].mean(axis=0).tolist()]
                                 for task in TASKS})
        full[arm] = {}
        for stage in range(1, 5):
            rows = read(path / f"stage{stage}.json")
            for task in TASKS:
                ids = keys[task] if stage == 4 else keys[task][::4]
                arr = validate(rows[task], ids, data)
                if stage == 4:
                    full[arm][task] = arr
                    arr = arr[::4]
                stats[arm]["probe"][task].append(arr.mean(axis=0).tolist())
    summaries = {name: {t: estimates(t, a[t]) for t in TASKS} for name, a in full.items()}
    for a, b in (("sequential", "initial"), ("replay", "initial"),
                 ("replay", "sequential"), ("replay", "exposure")):
        summaries[f"{a}_vs_{b}"] = {t: estimates(t, full[a][t]-full[b][t]) for t in TASKS}
    return dict(summary=summaries, stages=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.root)
    path = args.root / "skills/summary.json"
    if args.verify:
        check(result, read(path))
    else:
        write(path, result)
    for k, v in result["summary"].items():
        print(k, v["ring"]["accuracy"], v["route"]["accuracy"])
