"""Score the frozen two-row decision table after each visual learning intervention."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.decisions.games import CHAMPION, choices, play
from research.intervention.analysis import check
from research.intervention.confirm import CONDITIONS, routes, trial
from research.intervention.games import OUT
from research.intervention.retention import validate
from research.roadmap.analysis import ci


def actions(i, side):
    west, east = [choices(trial(i, side, f)) for f in (0, 1)]
    return west[3], west[1], east[1]


def config(i, side):
    t = trial(i, side, 0)
    return dict(world=t.seed, ordinary=t.ordinary, campaign=t.theater, side=side,
                actions=[asdict(a) for a in actions(i, side)], executor=CHAMPION, bias=1.25,
                noise=.10, seeds=[t.seed*10000 + side*4000 + j*97 for j in range(32)])


def simulate(job):
    i, side, folder, replay = job
    torch.set_num_threads(1)
    meta = config(i, side)
    file = folder / f"{i}_{side}.json"
    if file.exists() and not replay:
        if read(file)["config"] != meta:
            raise ValueError("Changed transfer procedure")
        return
    agent = HierarchicalStaffAgent(RuleBasedStaffBackend(), CHECKPOINT, bias_strength=meta["bias"])
    worlds = trial(i, side, 0).worlds()
    if any(env.current_player != side for env in worlds):
        raise ValueError("Wrong opening seat")
    scores = [[[play(env, side, agent, a, s) for s in meta["seeds"]]
               for a in actions(i, side)] for env in worlds]
    record = dict(config=meta, scores=scores)
    if replay:
        if read(file) != record:
            raise ValueError(f"Game mismatch for {file}")
    else:
        write(file, record)


def values(q, answers):
    # family x seat x question x layout, sharing default outcomes across questions
    picks = answers * np.array([1, 2])[None, None, :, None]
    return np.take_along_axis(q[:, :, None, :, :], picks[..., None], axis=-1)[..., 0]


def describe(x):
    return dict(overall=ci(x.mean(axis=(1, 2, 3)).reshape(4, 4)),
                bottom_east=ci(x[:, 0, 1].mean(axis=1).reshape(4, 4)))


def report(root):
    scores = []
    for i in range(16):
        for side in (0, 1):
            data = read(root / "transfer" / f"{i}_{side}.json")
            if data["config"] != config(i, side):
                raise ValueError("Unexpected transfer configuration")
            scores.append(data["scores"])
    raw = np.asarray(scores)
    if raw.shape != (32, 2, 3, 32) or not np.isin(raw, [0., .5, 1.]).all():
        raise ValueError("Invalid terminal scores")
    q = raw.mean(axis=-1).reshape(16, 2, 2, 3)
    panel = routes()
    results = {"fixed": values(q, np.zeros((16, 2, 2, 2), dtype=int))}
    for name in CONDITIONS:
        rows = read(root / "confirm" / f"{name}_route.json")["rows"]
        validate(rows, list(panel), panel)
        choices = np.array([r["choice"] for r in rows]).reshape(16, 2, 2, 2)
        results[name] = values(q, choices)
    differences = {f"replay_vs_{k}": results["replay"] - v
                   for k, v in results.items() if k != "replay"}
    return {k: describe(v) for k, v in (results | differences).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=2)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("collect", "replay", "verify"):
        modes.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    folder = args.root / "transfer"
    if args.collect or args.replay:
        if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
            raise ValueError("Wrong Champion checkpoint")
        if args.collect:
            folder.mkdir(exist_ok=True)
        jobs = [(i, side, folder, args.replay) for i in range(16) for side in (0, 1)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for n, _ in enumerate(pool.map(simulate, jobs), 1):
                if n % 4 == 0:
                    print("Verified" if args.replay else "Collected", n * 192, flush=True)
    else:
        summary = report(args.root)
        path = folder / "summary.json"
        if args.verify:
            check(summary, read(path))
        else:
            write(path, summary)
        print(summary["replay_vs_sequential"])
