"""Reconstruct fixed decision rules and paired whole-game effects without MLX."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import decision
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.alignment.probe import item
from research.intervention.analysis import check
from research.intervention.retention import validate
from research.intervention.skills import PROJECTOR, VLM, signature
from research.relearn.blend import MIXES
from research.relearn.games import OUT
from research.relearn.learn import ARMS, BETA, STEPS, development, right, summarize
from research.relearn.readout import verify as verify_readout
from research.relearn.score import FITTED, METHODS, panel, selections
from research.roadmap.analysis import ci


def audit(root):
    train, dev, plan = development()
    chosen = selections(root, train, dev, plan)
    sizes = {"blend": {str(p): summarize(read(root / "blend" / f"{p}.json")["rows"])
                       for p in MIXES}}
    for arm in ARMS:
        history = []
        sizes[arm] = {}
        for step in STEPS:
            checkpoint = read(root / arm / f"{step}.json")
            if history != checkpoint["steps"][:len(history)]:
                raise ValueError("Inconsistent training history")
            history = checkpoint["steps"]
            for s in history:
                if (not np.isfinite(list(s.values())).all() or s["norm"] < 0
                        or not 0 <= s["expected"] <= 1.000001 or s["kl"] < -1e-5):
                    raise ValueError("Invalid optimization step")
                if arm == "reward" and not np.isclose(
                        s["loss"], BETA*s["kl"]-s["expected"], atol=2e-6):
                    raise ValueError("Unexpected reward objective")
            sizes[arm][str(step)] = summarize(checkpoint["rows"])
    return chosen, sizes


def verify_rows(data, name, sha, images):
    cfg = data["config"]
    if cfg["arm"] != name or cfg["hash"] != sha or cfg["model"] != VLM.name:
        raise ValueError("Wrong inference model")
    for i, (row, image) in enumerate(zip(data["rows"], images, strict=True)):
        sample = item(image, "gap64" if name == "gap" else "plain")
        w, h = sample[0].size
        if (i != row["index"] or row["inputs"] != signature(sample)
                or row["size"] != [w, h] or row["grid"] != [1, h//16, w//16]
                or row["tokens"] != w*h//1024 or not np.isfinite(row["margins"]).all()
                or len(row["margins"]) != 2 or row["choice"] != decision(row["margins"])):
            raise ValueError("Changed observation or prediction")
    return right(data["rows"])


def interval(values):
    return ci(np.asarray(values, float).reshape(4, 8, -1).mean(axis=2))


def comparisons(scores, crossing, runs):
    # All scores are signed toward the right. Ties go left.
    n = len(runs)
    truth = (np.arange(n) % 4 >= 2).astype(int)
    picks = {k: (s > 0).astype(int) for k, s in scores.items()}
    picks.update(exact=truth, west=np.zeros(n, int), east=np.ones(n, int),
                 unguided=np.full(n, 2, int))
    values = np.array([[[r["score"] for r in draw] for draw in game] for game in runs])
    games = {k: values[np.arange(n), :, a] for k, a in picks.items()}
    accuracy = {k: (picks[k] == truth).reshape(-1, 4).astype(float) for k in scores}
    reference = accuracy["start"]
    perception = {}
    for k, correct in accuracy.items():
        delta = correct-reference
        effect = interval(delta[:, 2])
        paired = scores[k].reshape(-1, 4)
        perception[k] = dict(
            counts=correct.sum(axis=0).astype(int).tolist(),
            both=int(correct[:, 1:3].all(axis=1).sum()),
            ranks=int((paired[:, 2] > paired[:, 1]).sum()),
            col7=effect, total=interval(delta),
            gains=(delta > 0).sum(axis=0).tolist(), losses=(delta < 0).sum(axis=0).tolist(),
            crossing=crossing[k],
            clean=bool(effect[1] > 0 and (delta.sum(axis=0) >= 0).all()
                       and crossing[k] >= crossing["start"]))
    play = {}
    for k, result in games.items():
        delta = result-games["start"]
        play[k] = dict(score=float(result.mean()), vs_start=interval(delta),
                       vs_unguided=interval(result-games["unguided"]),
                       changes=int((picks[k] != picks["start"]).sum()),
                       better=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                       tied=int((delta == 0).sum()),
                       by_column=delta.mean(axis=1).reshape(-1, 4).mean(axis=0).tolist())
        if k in scores or k == "exact":
            corrected = (picks[k] == truth) & (picks["start"] != truth)
            introduced = (picks[k] != truth) & (picks["start"] == truth)
            play[k]["points_from_corrections"] = float(delta[corrected].sum())
            play[k]["points_from_regressions"] = float(delta[introduced].sum())
            opposite = values[np.arange(n), :, 1-picks[k]]
            play[k]["opposite"] = float(opposite.mean())
    turns = [[a["moves"] != b["moves"] for a, b, _ in game] for game in runs]
    first = [[a["moves"][0] != b["moves"][0] for a, b, _ in game] for game in runs]
    influence = dict(first=int(np.sum(first)), turn=int(np.sum(turns)),
                     terminal=int((games["west"] != games["east"]).sum()),
                     draws=int(values.shape[0]*values.shape[1]))
    return dict(perception=perception, play=play, influence=influence)


def report(root):
    chosen, dev = audit(root)
    images, crossings, runs = panel(root, read(root / "config.json")["ids"])
    scores, retention = {}, {}
    for name in METHODS:
        sha = chosen["models"][name]["hash"] if name in FITTED else PROJECTOR
        data = read(root / "test" / f"{name}.json")
        scores[name] = verify_rows(data, name, sha, images)
        if name != "gap":
            arr = validate(data["crossings"], list(crossings), crossings)
            retention[name] = int(arr[:, 0].sum()*2)
    scores["cutoff"] = scores["start"]-chosen["cutoff"]
    scores["readout"] = verify_readout(root, images)
    retention["readout"] = retention["cutoff"] = retention["gap"] = retention["start"]
    results = comparisons(scores, retention, runs)
    extra, _, repeat_runs = panel(root, read(root / "config.json")["ids"], replica=True)
    repeated = {}
    for name in ("start", "ce"):
        sha = PROJECTOR if name == "start" else chosen["models"][name]["hash"]
        saved = read(root / "replica/test" / f"{name}.json")
        repeated[name] = verify_rows(saved, name, sha, extra)
    repeated["readout"] = verify_readout(root, extra, replica=True)
    replica = comparisons(repeated, retention, repeat_runs)
    return dict(dev=dev, replica=replica, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    summary = report(args.root)
    dest = args.root / "summary.json"
    if args.verify:
        check(summary, read(dest))
    else:
        write(dest, summary)
    print(summary)
