"""Independent checks and paired statistics for binary visual trials."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import STYLES, decision
from clausewitz.llm.grounding import ROOT, reversal, score_matrix, trials


def load_values(trial, bank, root=ROOT):
    record = json.loads((root / "scores" / bank / f"{trial.seed}.json").read_text())
    cfg = record["config"]
    if cfg["trial"] != asdict(trial) or cfg["bank"] != bank or cfg["sectors"] != list(trial.sectors):
        raise ValueError(f"Mismatched trial {trial.seed}")
    for key, count in (("screen", cfg["screen_n"]), ("outcomes", cfg["eval_n"])):
        if not count:
            continue
        arr = np.asarray(record[key])
        if arr.shape != (2, 2, count) or not np.isin(arr, [-1, 0, 1]).all():
            raise ValueError("Invalid rollout log")
    if record["screen"]:
        selected = reversal(score_matrix(record["screen"]))
        if selected != record["reversal"]:
            raise ValueError("Screening result does not match stored outcomes")
    return score_matrix(record["outcomes"]), record


def paired_scores(q, choices):
    actual = np.arange(2)
    matched = q[actual, choices].mean()
    swapped = q[actual, choices[::-1]].mean()
    return {"matched": float(matched), "swapped": float(swapped),
            "benefit": float(matched-swapped), "changed": int(choices[0] != choices[1])}


def measure(rows, q, style):
    conditions = {}
    for task in ("read", "play"):
        group = [r for r in rows if r["task"] == task and r["style"] == style]
        n = 1 if style in ("gray", "blind") else 2
        if [r["member"] for r in group] != list(range(n)):
            raise ValueError("Missing or unordered siblings")
        if n == 2 and style != "full":
            if group[0]["prompts"] != group[1]["prompts"] or group[0]["image"] == group[1]["image"]:
                raise ValueError("Failed image intervention or prompt leaked sibling identity")
        for r in group:
            if not np.isfinite(r["margins"]).all() or decision(r["margins"]) != r["choice"]:
                raise ValueError("Invalid decision log")
        conditions[task] = group * (2 // n)
    reads = conditions["read"]
    hits = [r["choice"] == i for i, r in enumerate(reads)]
    choices = [r["choice"] for r in conditions["play"]]
    # Count exact ties separately since low precision can quantize small differences away.
    tie = [r["margins"][0] == r["margins"][1] for r in reads]
    favored = [r["margins"][0] - r["margins"][1] for r in reads]
    return dict(correct=sum(hits), both=int(all(hits)), read_ties=sum(tie),
                both_strict=int(all(hits) and not any(tie)),
                relative=int(favored[0] > favored[1]), relative_tie=int(favored[0] == favored[1]),
                letter_bias=sum((r["margins"][0] > 0) == (r["margins"][1] > 0) for r in reads),
                **paired_scores(q, choices))


def summarize(measures):
    values = np.array([m["benefit"] for m in measures])
    indices = np.random.default_rng(42).integers(len(values), size=(10000, len(values)))
    interval = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
    scores = {key: float(np.mean([r[key] for r in measures]))
              for key in ("matched", "swapped", "benefit")}
    sums = {key: sum(r[key] for r in measures) for key in measures[0] if key not in scores}
    return dict(n=len(values), **sums, **scores, bootstrap95=interval.tolist())


def report(root=ROOT, bank="dev", predictions="frozen", styles=STYLES):
    by_style = {k: [] for k in styles}
    audit = []
    for trial in trials(bank):
        q, record = load_values(trial, bank, root)
        rows = json.loads((root / predictions / f"{trial.seed}.json").read_text())
        for style in styles:
            by_style[style].append(measure(rows, q, style))
        advantage = q[:, 0] - q[:, 1]
        log = dict(seed=trial.seed, family=trial.family, flips=reversal(q),
                   average_gap=float(abs(advantage).mean()), selected=record["reversal"])
        if record["screen"]:
            estimated = score_matrix(record["screen"])
            best = np.argmax(estimated, axis=1)
            log["confirmed"] = bool(reversal(q) and np.array_equal(np.argmax(q, axis=1), best))
            log["screen_benefit"] = paired_scores(q, best)["benefit"]
        audit.append(log)
    results = {"leverage": audit}
    for group in ("all", "river", "cliff", "selected"):
        idx = [i for i, r in enumerate(audit) if group in ("all", r["family"])
               or (group == "selected" and r["selected"])]
        if idx:
            results[group] = {k: summarize([rows[i] for i in idx]) for k, rows in by_style.items()}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    summary = report(args.root)
    print(json.dumps(summary["all"], indent=2))
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
