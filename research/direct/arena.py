"""Matched test starts, re-observation at each decision and replayable endings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.games import (
    CHAMPION,
    DRAWS,
    OUT,
    WINDOW,
    active,
    actors,
    champion,
    initialize,
    legal,
    prefix,
    replay,
    result,
    rollout,
    seed,
    tasks,
)
from research.direct.learn import ARMS, SIZE
from research.direct.policy import predict, signature

PLAYERS = ("champion", "greedy", *ARMS, "one", "mask", "replay_early", "sequential_early")


def case(k):
    return tasks("test")[k // 2], k % 2


def keys(name):
    return range(3 * SIZE if name.endswith("_early") else 4 * SIZE)


def file(root, name, k):
    return root / name / f"{k:03}.json"


def start(root, k):
    task, side = case(k)
    saved = read(file(root, "starts", k))
    if saved["task"] != task or saved["side"] != side or saved["champion"] != CHAMPION:
        raise ValueError("Unmatched test start")
    env = replay(task, saved["prefix"], side)
    if not (env.done or active(env, side)):
        raise ValueError("Wrong decision time")
    return env


def query(policy, env, masked=False):
    actions = legal(env)
    logits = predict(policy, env, masked)
    if len(actions) != len(logits) or not np.isfinite(logits).all():
        raise ValueError("Bad policy output")
    return dict(
        inputs=signature(env, masked),
        actions=actions,
        logits=logits,
        pick=actions[int(np.argmax(logits))],
    )


def check_choice(env, row, masked=False):
    if (
        row["inputs"] != signature(env, masked)
        or row["actions"] != legal(env)
        or len(row["logits"]) != len(row["actions"])
        or not np.isfinite(row["logits"]).all()
        or row["actions"][int(np.argmax(row["logits"]))] != row["pick"]
    ):
        raise ValueError("Mismatched Qwen observation or action")


def advance(env, task, side, i):
    key = seed(task, side, i + 1)
    env.rng = np.random.default_rng(key)
    return key


def infer(root, k, policy, digest, masked=False):
    task, side = case(k)
    env = start(root, k)
    rows = []
    for i in range(WINDOW):
        if not active(env, side):
            break
        advance(env, task, side, i)
        row = query(policy, env, masked)
        rows.append(row)
        env.step(row["pick"])
    return dict(weights=digest, rows=rows)


def play(root, name, k, stored=None):
    task, side = case(k)
    env = start(root, k)
    arm = "replay" if name == "one" else name
    ai = arm not in ("champion", "greedy")
    rows = read(file(root / "answers", arm, k))["rows"] if ai else []
    moves = []
    for i in range(WINDOW):
        if not active(env, side):
            break
        key = advance(env, task, side, i)
        if ai and (name != "one" or i == 0):
            check_choice(env, rows[i], name == "mask")
            action = rows[i]["pick"]
        elif stored is not None:
            action = stored["moves"][i]
        else:
            mode = "greedy" if name == "greedy" else "defer"
            action = int(actors(champion(), key, mode)[0].act(env))
        moves.append(action)
        env.step(action)
    if ai and name != "one" and len(rows) != len(moves):
        raise ValueError("Unexpected prediction count")
    if env.done:
        games = [dict(moves=[], **result(env, side))]
    else:
        games = [
            rollout(env, task, side, j, stored=None if stored is None else stored["games"][j])
            for j in range(DRAWS)
        ]
    return dict(moves=moves, games=games)


def job(args):
    root, mode, name, k = args
    dest = file(root, name, k)
    if name == "starts":
        task, side = case(k)
        if mode == "verify":
            start(root, k)
            return
        data = dict(task=task, side=side, champion=CHAMPION, prefix=prefix(task, side))
    else:
        data = play(root, name, k, read(dest) if mode == "verify" else None)
    if mode != "run" or dest.exists():
        if data != read(dest):
            raise ValueError((name, k, "Test replay changed"))
    else:
        write(dest, data)


def collect(root, names, mode, workers, follow):
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for name in names:
            (root / name).mkdir(parents=True, exist_ok=True)
            arm = "replay" if name == "one" else name
            if follow and arm not in ("starts", "greedy", "champion"):
                while not all(file(root / "answers", arm, k).exists() for k in keys(name)):
                    sleep(4)
            jobs = [(root, mode, name, k) for k in keys(name)]
            for i, _ in enumerate(pool.map(job, jobs), 1):
                if i % 20 == 0:
                    print(name, i, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=("controls", "players", "all"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--mode", choices=("run", "verify", "resimulate"), default="run")
    cli.add_argument("--follow", action="store_true")
    args = cli.parse_args()
    names = []
    if args.part != "players":
        names.extend(["starts", "champion", "greedy"])
    if args.part != "controls":
        names.extend(
            ["replay", "one", "replay_early", "sequential", "sequential_early", "readout", "mask"]
        )
    collect(args.root, names, args.mode, args.workers, args.follow)
