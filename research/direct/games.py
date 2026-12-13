"""Exhaustive single-action rollouts on training boards. No model inference required."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.midgame.games import CHAMPION, SITES, actors, champion, initialize, result, run, world

OUT = Path("results/direct")
FIT, AUDIT, WINDOW, DRAWS = 4, 2, 3, 4


def tasks(split):
    first = {"train": 160000000, "test": 170000000}[split]
    return [
        dict(split=split, campaign=c, site=s, seed=first + 1000 * i + j)
        for i, c in enumerate(THEATER_ORDER)
        for j, s in enumerate(SITES)
    ]


def seed(task, side, index):
    return task["seed"] * 1000 + side * 500 + index * 10


def legal(env):
    return np.flatnonzero(env.action_mask()).tolist()


def active(env, side):
    return not env.done and env.current_player == side and env.turn == 3


def prefix(task, side, offset=0):
    env = world(task)
    pair = actors(champion(), seed(task, side, 0), "defer")
    moves = run(env, side, pair, prefix=True)
    for _ in range(offset):
        if not active(env, side):
            break
        moves.append(int(pair[0].act(env)))
        env.step(moves[-1])
    return moves


def replay(task, moves, side=None, offset=0):
    env = world(task)
    count = 0
    for move in moves:
        if side is not None:
            if active(env, side):
                count += 1
            if count > offset or (count and not active(env, side)):
                raise ValueError("Prefix crossed the intervention")
        env.step(move)
    if side is not None and not env.done:
        if active(env, side):
            if count != offset:
                raise ValueError("Prefix stopped at wrong decision")
        elif not count:
            raise ValueError("Prefix stopped before the intervention")
    return env


def rollout(start, task, side, j, action=None, stored=None):
    """Match streams before the forced move, then play the same continuation policy."""
    env = deepcopy(start)
    key = seed(task, side, 10 + j)
    env.rng = np.random.default_rng(key)
    if action is not None:
        env.step(action)
    if stored is None:
        moves = run(env, side, actors(champion(), key, "defer"))
    else:
        moves = stored["moves"]
        for move in moves:
            env.step(move)
    record = dict(moves=moves, **result(env, side))
    if stored is not None and record != stored:
        raise ValueError("Ending mismatch")
    return record


def path(root, k):
    return root / "train" / f"{k:03}.json"


def position(record):
    return replay(record["task"], record["prefix"])


def rewards(record, audit=False):
    rows = record["trials"]
    return np.array(
        [[r["score"] for r in (trials[FIT:] if audit else trials[:FIT])] for trials in rows], dtype=float
    ).mean(axis=1)


def validate(record, k, verify=False):
    task, side = tasks("train")[k // 2], k % 2
    env = replay(task, record["prefix"], side, k % WINDOW)
    if record["task"] != task or record["side"] != side or record["champion"] != CHAMPION:
        raise ValueError("Wrong training position")
    actions = legal(env) if active(env, side) else []
    if actions != record["actions"] or len(record["trials"]) != len(actions):
        raise ValueError("Incomplete legal set")
    for a, trials in zip(actions, record["trials"], strict=True):
        if len(trials) != FIT + AUDIT or any(t["score"] not in (0, 0.5, 1) for t in trials):
            raise ValueError("Invalid returns")
        if verify:
            for j, t in enumerate(trials):
                rollout(env, task, side, j, a, t)


def collect(job):
    root, k, mode = job
    dest = path(root, k)
    if mode == "verify" or (mode == "run" and dest.exists()):
        validate(read(dest), k, True)
        return
    task, side = tasks("train")[k // 2], k % 2
    moves = prefix(task, side, k % WINDOW)
    env = replay(task, moves)
    actions = legal(env) if active(env, side) else []
    trials = [[rollout(env, task, side, j, a) for j in range(FIT + AUDIT)] for a in actions]
    data = dict(task=task, side=side, champion=CHAMPION, prefix=moves, actions=actions, trials=trials)
    validate(data, k)
    if mode == "resimulate":
        if read(dest) != data:
            raise ValueError("Different actor results")
    else:
        write(dest, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--mode", choices=("run", "verify", "resimulate"), default="run")
    args = cli.parse_args()
    (args.root / "train").mkdir(parents=True, exist_ok=True)
    jobs = [(args.root, i, args.mode) for i in range(2 * len(tasks("train")))]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for i, _ in enumerate(pool.map(collect, jobs), 1):
            print(i, flush=True)
