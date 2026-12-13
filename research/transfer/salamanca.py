"""Exploratory follow-up. Compare all 54 moves on independent paired streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.arena import file
from research.direct.games import initialize, legal, rollout
from research.direct.policy import cells
from research.transfer.games import opening, tasks
from research.transfer.learn import ARMS, OUT

K = 133
REPEATS = 32


def start(root):
    task = tasks("new")[K // 2]
    saved = read(file(root / "new", "starts", K))
    env = opening(root / "new", K, task, 1, saved)
    if task["site"] != "salamanca" or task["seed"] != 200002030 or len(legal(env)) != 54:
        raise ValueError("Different position")
    return task, saved, env


def batch(job):
    root, mode, i = job
    task, _, env = start(root)
    action = legal(env)[i]
    # Only override the seed for rollout streams. The actual position is unchanged.
    stream = dict(task, seed=230000000)
    path = file(root, "salamanca", i)
    saved = read(path) if mode == "verify" else None
    games = [
        rollout(env, stream, 1, j, action=action, stored=saved["games"][j] if saved else None)
        for j in range(REPEATS)
    ]
    data = dict(k=K, action=action, cell=cells(env)[i], games=games)
    if mode == "run":
        write(path, data)
    elif data != read(path):
        raise ValueError("Counterfactual mismatch")


def summary(root):
    _, saved, env = start(root)
    rows = [read(file(root, "salamanca", i)) for i in range(len(legal(env)))]
    scores = np.array([[t["score"] for t in r["games"]] for r in rows])
    picks = {a: legal(env).index(read(file(root / "new", a, K))["moves"][0]) for a in ARMS}
    picks["teacher"] = int(np.argmax(saved["teacher"]))
    delta = scores[picks["guided"]] - scores[picks["teacher"]]
    draws = np.random.default_rng(2026).choice(delta, size=(20000, len(delta))).mean(axis=1)
    return dict(
        picks=picks,
        means=scores.mean(axis=1).tolist(),
        halves=[v.mean(axis=1).tolist() for v in np.split(scores, 2, axis=1)],
        difference=[float(delta.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "verify", "resimulate"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.mode == "run":
        (args.root / "salamanca").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for i, _ in enumerate(pool.map(batch, [(args.root, args.mode, k) for k in range(54)]), 1):
            print(i, flush=True)
    print(summary(args.root)["difference"])
