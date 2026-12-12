"""Post hoc matched control for the duration of sector guidance on the same worlds."""

import argparse
from pathlib import Path

import numpy as np

from clausewitz.llm.grounding import ROOT
from clausewitz.llm.route_games import novel_trials
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write


def interval(values):
    # A world owns both layouts, both seats and all four simulator replicates.
    values = np.asarray(values).reshape(16, 2).mean(axis=1)
    rng = np.random.default_rng(42)
    draws = values[rng.integers(16, size=(10000, 16))].mean(axis=1)
    return dict(mean=float(values.mean()), interval=np.percentile(draws, [2.5,97.5]).tolist())


def duration(root):
    frozen, trained = "frozen", read(root/"confirmation/selection.json")["selected"]
    results = {}
    gains = {}
    for name in (frozen, trained):
        rows = read(root/"confirmation"/f"{name}_novel.json")
        cases = []
        for t in novel_trials():
            short = read(root/"one_turn"/f"{t.seed}.json")
            full = read(root/"games"/f"{t.seed}.json")
            if short["config"] != dict(full["config"], one_turn=True):
                raise ValueError("Changed simulation settings")
            outcomes = np.array([short["scores"], full["scores"]])
            if outcomes.shape != (2, 2, 3, 4) or not np.isin(outcomes, [0,.5,1]).all():
                raise ValueError("Incomplete outcomes")
            if not np.array_equal(outcomes[0,:,2], outcomes[1,:,2]):
                raise ValueError("Unguided games diverged")
            q = outcomes.mean(axis=-1)
            choice = [r["choice"] for r in rows if r["seed"] == t.seed and r["style"] == "marked"]
            matched = q[:, [0,1], choice].mean(axis=1)
            swapped = q[:, [0,1], choice[::-1]].mean(axis=1)
            fixed = q[:, :, 0].mean(axis=1)
            cases.append([matched, swapped, fixed, q[:,:,2].mean(axis=1)])
        scores = np.array(cases)
        matched, swapped, fixed, neutral = scores.transpose(1,0,2)
        advantage = matched - swapped
        gains[name] = matched
        results[name] = dict(
            one_turn=interval(advantage[:,0]), persistent=interval(advantage[:,1]),
            change=interval(advantage[:,1]-advantage[:,0]),
            versus_fixed=interval(matched[:,1]-fixed[:,1]),
            versus_neutral=interval(matched[:,1]-neutral[:,1]),
            by_mode=scores.mean(axis=0).tolist(),
        )
    results["trained_minus_frozen"] = interval(gains[trained][:,1] - gains[frozen][:,1])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = duration(args.root)
    write(args.root/"duration.json", report)
    print(report)
