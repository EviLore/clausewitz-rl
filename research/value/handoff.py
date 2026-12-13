"""Exploratory hand-offs from the same opening games, with paired fresh continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.arena import file
from research.direct.games import initialize, result, rollout
from research.transfer.analysis import interval
from research.value.games import OUT
from research.value.play import PLAYERS, arena, cases

HORIZONS = (1, 3, 10, 30)
DRAWS = 4


def sample(job):
    root, mode, name, k = job
    path = file(root / "handoff", name, k)
    saved = read(path) if mode == "verify" else None
    record = read(file(root / "matches", name, k))
    t, side = cases()[k // 2], k % 2
    env = arena(t)
    count = index = 0
    rows = []
    for i, h in enumerate(HORIZONS):
        while not env.done and count < h:
            count += int(env.current_player == side)
            env.step(record["moves"][index])
            index += 1
        stream = dict(t, seed=280000000 + 10 * (k // 2) + i)
        endings = (
            [dict(moves=[], **result(env, side))]
            if env.done
            else [
                rollout(env, stream, side, j, stored=None if saved is None else saved[i]["endings"][j])
                for j in range(DRAWS)
            ]
        )
        rows.append(dict(horizon=h, decisions=count, index=index, endings=endings))
    if mode in ("run", "follow"):
        write(path, rows)
    elif rows != read(path):
        raise ValueError("Different hand-off outcome")


def summarize(root):
    scores = {}
    for name in PLAYERS:
        rows = [read(file(root / "handoff", name, k)) for k in range(len(cases()) * 2)]
        scores[name] = np.array([[np.mean([g["score"] for g in x["endings"]]) for x in r] for r in rows])
    return [
        dict(
            horizon=h,
            scores={a: interval(v[:, i]) for a, v in scores.items()},
            contrast=interval(scores["combined"][:, i] - scores["guided"][:, i]),
        )
        for i, h in enumerate(HORIZONS)
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "follow", "verify", "resimulate"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    queue = []
    for name in PLAYERS:
        if args.mode in ("run", "follow"):
            (args.root / "handoff" / name).mkdir(parents=True, exist_ok=True)
        for k in range(len(cases()) * 2):
            if args.mode != "follow" or not file(args.root / "handoff", name, k).exists():
                queue.append((args.root, args.mode, name, k))
    with ProcessPoolExecutor(args.workers, initializer=initialize) as pool:
        last = monotonic()
        while queue:
            ready = [
                q
                for q in queue
                if args.mode != "follow" or file(args.root / "matches", q[2], q[3]).exists()
            ]
            if ready:
                for job, _ in zip(ready, pool.map(sample, ready), strict=True):
                    queue.remove(job)
                    print("remaining", len(queue), flush=True)
                last = monotonic()
            elif monotonic() - last > 900:
                raise TimeoutError("No new matches")
            else:
                sleep(5)
    print(summarize(args.root))
