"""Matched starts and CPU continuations for the transfer panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.maps import TRANSFER_SITES
from research.direct.arena import advance, file
from research.direct.games import (
    CHAMPION,
    DRAWS,
    SITES,
    THEATER_ORDER,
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
)
from research.transfer.learn import ARMS, OUT, PREVIOUS, signature, teacher, view

PANELS = {
    "new": (200000000, TRANSFER_SITES, 2, ARMS),
    "familiar": (210000000, SITES, 1, ("original", "guided")),
}


def tasks(split):
    base, sites, n, _ = PANELS[split]
    return [
        dict(split=split, campaign=c, site=s, seed=base + 1000 * i + 10 * j + r)
        for i, c in enumerate(THEATER_ORDER)
        for j, s in enumerate(sites)
        for r in range(n)
    ]


def cases():
    for split, (_, _, _, arms) in PANELS.items():
        for k, task in enumerate(tasks(split)):
            for side in (0, 1):
                yield split, 2 * k + side, task, side, arms


def opening(folder, k, task, side, stored=None):
    moves = prefix(task, side) if stored is None else stored["prefix"]
    env = replay(task, moves, side)
    probs = [] if env.done else teacher(env) if stored is None else stored["teacher"]
    if not env.done and (
        len(probs) != len(legal(env)) or min(probs) < 0 or not np.isclose(sum(probs), 1)
    ):
        raise ValueError("Bad reference distribution")
    data = dict(task=task, side=side, champion=CHAMPION, prefix=moves, teacher=probs)
    if stored is None:
        write(file(folder, "starts", k), data)
    elif stored != data:
        raise ValueError("Different start")
    return env


def choice(env, row, arm, swap=False):
    if (
        row["inputs"] != signature(env, view(env, arm, swap))
        or row["actions"] != legal(env)
        or len(row["logits"]) != len(row["actions"])
        or not np.isfinite(row["logits"]).all()
        or row["actions"][int(np.argmax(row["logits"]))] != row["pick"]
    ):
        raise ValueError("Mismatched image, legal actions or prediction")


def source(root, previous, arm):
    return (previous, "replay") if arm == "original" else (root, arm)


def play(env, task, side, arm, answers=None, stored=None):
    moves = []
    for i in range(WINDOW):
        if not active(env, side):
            break
        key = advance(env, task, side, i)
        if answers is None:
            action = (
                int(actors(champion(), key, "defer")[0].act(env))
                if stored is None
                else stored["moves"][i]
            )
        else:
            row = answers["rows"][i]
            choice(env, row, arm)
            if i == 0 and task["split"] == "new":
                choice(env, answers["swapped"], arm, True)
            action = row["pick"]
        env.step(action)
        moves.append(action)
    if answers is not None and (
        len(moves) != len(answers["rows"])
        or (answers["swapped"] is not None) != bool(moves and task["split"] == "new")
    ):
        raise ValueError("Bad number of predictions")
    games = (
        [dict(moves=[], **result(env, side))]
        if env.done
        else [
            rollout(env, task, side, j, stored=None if stored is None else stored["games"][j])
            for j in range(DRAWS)
        ]
    )
    return dict(moves=moves, games=games)


def worker(job):
    root, previous, mode, split, k, task, side, arm = job
    folder = root / split
    dest = file(folder, arm, k)
    verify = mode == "verify"
    if mode == "controls" and dest.exists():
        return
    build = mode == "controls" or (mode == "resimulate" and arm == "champion")
    path = file(folder, "starts", k)
    saved = read(path) if not build or mode == "resimulate" else None
    if mode == "resimulate" and build:
        if prefix(task, side) != saved["prefix"]:
            raise ValueError("Champion prefix changed")
    env = opening(folder, k, task, side, saved)
    if mode == "resimulate" and build and not env.done and teacher(env) != saved["teacher"]:
        raise ValueError("Champion probabilities changed")
    answers = None
    if arm != "champion":
        answers = read(file(folder / "answers", arm, k))
        base, name = source(root, previous, arm)
        if answers["weights"] != read(base / name / "lock.json")["stages"][3]["hash"]:
            raise ValueError("Different checkpoint")
    data = play(env, task, side, arm, answers, read(dest) if verify else None)
    if mode in ("verify", "resimulate"):
        if data != read(dest):
            raise ValueError("Different ending")
    else:
        write(dest, data)


def finish_live(pool, root, previous):
    """Run CPU continuations alongside inference. Answer writes are atomic."""
    pending = list(jobs(root, previous, "finish"))
    last = monotonic()
    while pending:
        ready = [job for job in pending if file(root / job[3] / "answers", job[-1], job[4]).exists()]
        if ready:
            list(pool.map(worker, ready))
            for job in ready:
                pending.remove(job)
            last = monotonic()
            print("remaining", len(pending), flush=True)
        elif monotonic() - last > 900:
            raise TimeoutError("No new inference records in 15 minutes")
        else:
            sleep(8)


def jobs(root, previous, mode):
    for split, k, task, side, arms in cases():
        names = (
            ("champion",) if mode == "controls" else arms if mode == "finish" else ("champion", *arms)
        )
        for name in names:
            if mode in ("controls", "finish"):
                if name == "champion":
                    (root / split / "starts").mkdir(exist_ok=True, parents=True)
                (root / split / name).mkdir(exist_ok=True, parents=True)
                if mode == "finish" and file(root / split, name, k).exists():
                    continue
            yield root, previous, mode, split, k, task, side, name


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("controls", "finish", "follow", "verify", "resimulate"))
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=initialize) as pool:
        if args.mode == "follow":
            finish_live(pool, args.root, args.previous)
            raise SystemExit
        for i, _ in enumerate(pool.map(worker, jobs(args.root, args.previous, args.mode)), 1):
            if i % 20 == 0:
                print(i, flush=True)
