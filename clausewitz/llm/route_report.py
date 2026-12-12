"""Audit experiment histories and summarize trial-level decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.choice_probe import decision
from clausewitz.llm.grounding import ROOT, trials
from clausewitz.llm.grounding_metrics import load_values, paired_scores, summarize
from clausewitz.llm.route_study import ARMS, schedule, step_groups, write


def read(path):
    return json.loads(path.read_text())


def probability_correct(row):
    """Probability under the same counterbalanced policy used for training."""
    left, right = row["margins"]
    sign = 1 - 2 * row["member"]
    return float(np.exp(-np.logaddexp(0., -sign * (left - right) * .5)))


def retention(folder):
    """Rows are stages, columns are campaigns. Four fixed images per cell."""
    accuracy, probability = [], []
    for i in range(1, 5):
        subset = read(folder/f"stage{i}.json")
        hits, probs = [], []
        for j in range(len(THEATER_ORDER)):
            seeds = (81000 + j*8, 81006 + j*8)
            group = [r for r in subset if r["seed"] in seeds]
            if sorted((r["seed"], r["member"]) for r in group) != [
                    (s, m) for s in seeds for m in (0, 1)]:
                raise ValueError("Wrong stage evaluation cases")
            hits.append(sum(r["member"] == r["choice"] for r in group))
            probs.append(float(np.mean([probability_correct(r) for r in group])))
        accuracy.append(hits)
        probability.append(probs)
    bwt = float(np.mean([probability[-1][i] - probability[i][i] for i in range(3)]))
    return dict(retention_out_of_four=accuracy, probability_matrix=probability,
                probability_backward_transfer=bwt)


def validate_history(folder):
    cfg = read(folder/"config.json")
    history = read(folder/"history.json")
    arm = ARMS[cfg["arm"]]
    groups = list(step_groups(list(schedule(arm, cfg["seed"])), arm.schedule == "unpaired"))
    reference = read(folder/"reference.json")
    seen = {}
    duplicates = 0
    for step, (group, log) in enumerate(zip(groups, history, strict=True)):
        expected = [(stage, trial.seed, member, reverse)
                    for stage, _, trial, members, reverse in group for member in members]
        for target, record in zip(expected, log["records"], strict=True):
            pair = (record["seed"], record["member"])
            if target != (log["stage"], *pair, record["reverse"]) or step != log["step"]:
                raise ValueError("Wrong sampled position")
            keys = (record["key"], record["swapped"])
            if not all(k in reference for k in keys):
                raise ValueError("Missing reference input")
            if pair in seen:
                duplicates += 1
                if keys != seen[pair]:
                    raise ValueError("Replay did not reproduce original input")
            seen[pair] = keys
    if duplicates != (12 if arm.schedule == "replay" else 0):
        raise ValueError("Incorrect number of replays")
    done = read(folder/"done.json")
    if not done["reload"]:
        raise ValueError("Missing reload check")
    if arm.placement in ("merger", "both") and not any(x["vision_tower"] > 0 for x in history):
        raise ValueError("No gradient reached the merger")
    return dict(steps=len(history), repeated=duplicates, tokens=sum(
        r["tokens"] for h in history for r in h["records"]), seconds=done["seconds"],
        peak_gb=done["peak"]/1e9, mean_kl=float(np.mean([x["kl"] for x in history])),
        changed=sum(v > 0 for v in done["deltas"].values()), trainable=len(done["deltas"]))


def route_summary(rows, cases, style, bank, root=ROOT):
    results = []
    by_seed = {}
    for r in rows:
        if r["style"] == style:
            by_seed.setdefault(r["seed"], []).append(r)
    if set(by_seed) != {t.seed for t in cases}:
        raise ValueError("Evaluation set mismatch")
    for trial in cases:
        pair = by_seed[trial.seed]
        if [r["member"] for r in pair] != [0, 1]:
            raise ValueError("Broken pair order")
        for r in pair:
            if not np.isfinite(r["margins"]).all() or decision(r["margins"]) != r["choice"]:
                raise ValueError("Incorrect choice or invalid log odds")
        if (pair[0]["inputs"] == pair[1]["inputs"]) != (style == "gray"):
            raise ValueError("Unexpected duplicate or mismatched control inputs")
        choices = [r["choice"] for r in pair]
        hits = [i == c for i,c in enumerate(choices)]
        ties = [r["margins"][0] == r["margins"][1] for r in pair]
        if bank == "novel":
            record = read(root/"games"/f"{trial.seed}.json")
            if record["config"]["trial"] != vars(trial):
                raise ValueError("Wrong full game")
            q = np.mean(record["scores"], axis=-1)
        else:
            q, _ = load_values(trial, bank, root)
        results.append(dict(correct=sum(hits), both=int(all(hits)), ties=sum(ties),
                            strict=int(all(hits) and not any(ties)), **paired_scores(q, choices)))
    result = summarize(results)
    p = np.array([probability_correct(r) for r in rows if r["style"] == style])
    result["mean_p_correct"] = float(p.mean())
    result["brier"] = float(np.mean((1.-p)**2))
    if bank == "novel":
        # Seats share a starting board. Resample at the world level.
        benefits = np.array([r["benefit"] for r in results]).reshape(-1, 2).mean(axis=1)
        idx = np.random.default_rng(42).integers(len(benefits), size=(10000, len(benefits)))
        result["bootstrap95"] = np.percentile(benefits[idx].mean(axis=1), [2.5,97.5]).tolist()
    return result


def development(folder, root=ROOT):
    summary = {}
    for name in ARMS:
        path = folder/name
        if not (path/"done.json").exists():
            continue
        rows = read(path/"dev.json")
        info = {style: route_summary(rows, trials("dev"), style, "dev", root)
                for style in sorted({x["style"] for x in rows})}
        if name != "frozen":
            info["training"] = validate_history(path)
            info.update(retention(path))
            if name == "joint_data":
                info["probability_backward_transfer"] = None
        summary[name] = info
    return summary


def select(summary):
    if set(summary) != set(ARMS):
        raise ValueError("Cannot choose from incomplete experiments")
    return max((k for k in ARMS if k not in ("frozen","gray")), key=lambda k: (
        summary[k]["marked"]["strict"], summary[k]["marked"]["correct"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    results = development(args.root/"study", args.root)
    for name, info in results.items():
        print(name, info["marked"])
    write(args.root/"development.json", results)
