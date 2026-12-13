"""Generate short roll-in starts and independent all-action retention probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.maps import TRANSFER_SITES
from research.direct.arena import file
from research.direct.games import (
    CHAMPION,
    SITES,
    THEATER_ORDER,
    active,
    actors,
    champion,
    initialize,
    legal,
    replay,
    result,
    run,
    seed,
    world,
)

OUT = Path("results/value")
ARMS = ("sequential", "replay", "anchor", "combined")
STAGES = ("Open", "Villages", "Fog", "Winter", "New sites", "Greedy rival")
N = 8
PROBE = 4
SCREEN = 3
EXTEND = 5


def task(split, k):
    st, i = divmod(k, N)
    if st >= len(STAGES) or k < 0:
        raise ValueError(k)
    base = {"train": 250000000, "probe": 260000000}[split]
    pool = SITES if st < 4 else TRANSFER_SITES[:N]
    return dict(
        split=split,
        campaign=THEATER_ORDER[st if st < 4 else (i // 2 + st) % 4],
        site=pool[(i + st + (split == "probe") * 3) % len(pool)],
        seed=base + k,
        greedy=st == 5,
    )


def pair(t, key):
    mine, rival = actors(champion(), key, "defer")
    rival.deterministic = t["greedy"]
    return mine, rival


def start(t, side, stored=None):
    if stored is None:
        moves = run(world(t), side, pair(t, seed(t, side, 0)), prefix=True)
    else:
        moves = stored["moves"]
    env = replay(t, moves, side)
    row = dict(task=t, side=side, moves=moves, champion=CHAMPION)
    if stored is not None and row != stored:
        raise ValueError("Different start")
    return row, env


def trial(env, t, side, j, a, saved=None):
    branch = deepcopy(env)
    key = seed(t, side, 10 + j)
    branch.rng = np.random.default_rng(key)
    branch.step(a)
    if saved is None:
        moves = run(branch, side, pair(t, key))
    else:
        moves = saved["moves"]
        for m in moves:
            branch.step(m)
    row = dict(moves=moves, **result(branch, side))
    if saved is not None and saved != row:
        raise ValueError("Different rollout")
    return row


def means(trials):
    return np.array([np.mean([g["score"] for g in games]) for games in trials])


def collect(job):
    root, split, k, mode = job
    path = file(root, split, k)
    if mode == "run" and path.exists():
        return
    saved = read(path) if mode == "verify" else None
    t, side = task(split, k), k % 2
    row, env = start(t, side, saved["start"] if saved else None)
    data = dict(start=row)
    if split == "probe":
        actions = legal(env) if active(env, side) else []
        trials = [
            [trial(env, t, side, j, a, saved["trials"][i][j] if saved else None) for j in range(PROBE)]
            for i, a in enumerate(actions)
        ]
        data.update(actions=actions, trials=trials)
    if mode == "run":
        write(path, data)
    elif read(path) != data:
        raise ValueError("Different trajectories")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "verify", "resimulate"))
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--root", type=Path, default=OUT)
    args = cli.parse_args()
    for folder in ("train", "probe"):
        (args.root / folder).mkdir(exist_ok=True, parents=True)
    jobs = [(args.root, s, k, args.mode) for s in ("train", "probe") for k in range(N * len(STAGES))]
    with ProcessPoolExecutor(args.workers, initializer=initialize) as pool:
        for i, _ in enumerate(pool.map(collect, jobs), 1):
            print(i, flush=True)
