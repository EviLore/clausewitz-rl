"""Fork paired Champion games at the first friendly decision of turn three."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.evaluation import checkpoint_info
from clausewitz.llm.grounding import CHECKPOINT
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.replay import PolicyAgent
from research.intervention.vision import render
from research.selector.games import (CHAMPION, SITES, Executor, file, fingerprint,
                                     initialize, player, world)

OUT = Path("results/midgame")
TURN = 3
OPTIONS = ("center", "greedy")
SIZES = {"train": 10, "test": 16}
DRAWS = {"train": 4, "test": 2}


def cases(split):
    start = {"train": 70000000, "test": 80000000}[split]
    return [dict(split=split, campaign=c, site=site, seed=start+100000*a+1000*b+j)
            for a, c in enumerate(THEATER_ORDER) for b, site in enumerate(SITES)
            for j in range(SIZES[split])]


def stream(t, side, draw=-1):
    # Separate prefix and continuation streams. Match both choices within each draw.
    return 1000*t["seed"] + 100*side + 10*(1+draw)


def actors(base, seed, mode):
    return Executor(player(base, seed+1), mode, seed+2), player(base, seed+3)


def ready(env, side):
    return env.turn == TURN and env.current_player == side


def run(env, side, pair, prefix=False):
    moves = []
    while not env.done and not (prefix and ready(env, side)):
        a = int(pair[int(env.current_player != side)].act(env))
        moves.append(a)
        env.step(a)
    return moves


def outcome(env):
    if not env.done:
        raise ValueError("Incomplete trajectory")
    return dict(score=(1+env.outcome(0))/2, reason=env.end_reason)


def result(env, side):
    final = outcome(env)
    if side:
        final["score"] = 1-final["score"]
    return final


def branch(base, position, side, seed, mode):
    env = deepcopy(position)
    env.rng = np.random.default_rng(seed)
    return dict(moves=run(env, side, actors(base, seed, mode)), **result(env, side))


def sample(base, t, side):
    env = world(t)
    prefix = run(env, side, actors(base, stream(t, side), OPTIONS[0]), prefix=True)
    if env.done:
        return dict(side=side, prefix=prefix, early=result(env, side))
    image = fingerprint(render(env))
    pairs = [[branch(base, env, side, stream(t, side, j), mode) for mode in OPTIONS]
             for j in range(DRAWS[t["split"]])]
    return dict(side=side, prefix=prefix, image=image, pairs=pairs)


def restore(t, row):
    env = world(t)
    side = row["side"]
    for a in row["prefix"]:
        if env.done or ready(env, side):
            raise ValueError("Prefix crossed decision")
        env.step(a)
    if env.done:
        if row.get("early") != result(env, side) or "pairs" in row or "image" in row:
            raise ValueError("Incorrect early result")
    elif not ready(env, side) or "early" in row or fingerprint(render(env)) != row["image"]:
        raise ValueError("Incorrect decision view")
    return env


def config(t):
    return dict(case=t, champion=CHAMPION, turn=TURN, modes=list(OPTIONS), draws=DRAWS[t["split"]])


def validate(t, record, replay=False):
    if record["config"] != config(t) or [x["side"] for x in record["rows"]] != [0, 1]:
        raise ValueError("Wrong configuration or seats")
    for row in record["rows"]:
        if replay:
            position = restore(t, row)
        if "early" in row:
            if row["early"]["score"] not in (0., .5, 1.) or "pairs" in row or "image" in row:
                raise ValueError("Bad early ending")
            continue
        if len(row["pairs"]) != DRAWS[t["split"]]:
            raise ValueError("Incorrect continuation count")
        for j, pair in enumerate(row["pairs"]):
            if len(pair) != len(OPTIONS):
                raise ValueError("Incomplete pair")
            for trial in pair:
                if trial["score"] not in (0., .5, 1.) or not trial["moves"]:
                    raise ValueError("Invalid game")
                if replay:
                    env = deepcopy(position)
                    env.rng = np.random.default_rng(stream(t, row["side"], j))
                    for a in trial["moves"]:
                        env.step(a)
                    if trial != dict(moves=trial["moves"], **result(env, row["side"])):
                        raise ValueError("Continuation failed to replay")


@lru_cache(maxsize=1)
def champion():
    if checkpoint_info(CHECKPOINT)["sha256"] != CHAMPION:
        raise ValueError("Unexpected Champion")
    return PolicyAgent(CHECKPOINT, deterministic=False)


def collect(job):
    root, t, mode = job
    path = file(root, t)
    if mode == "verify" or (mode == "run" and path.exists()):
        validate(t, read(path), replay=True)
        return
    record = dict(config=config(t), rows=[sample(champion(), t, side) for side in (0, 1)])
    validate(t, record)
    if mode == "resimulate":
        if record != read(path):
            raise ValueError("Actor mismatch")
    else:
        write(path, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=SIZES)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--mode", choices=("run", "verify", "resimulate"), default="run")
    args = cli.parse_args()
    (args.root / args.split).mkdir(exist_ok=True, parents=True)
    tasks = [(args.root, t, args.mode) for t in cases(args.split)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for i, _ in enumerate(pool.map(collect, tasks), 1):
            if i % 40 == 0:
                print(i, args.split, flush=True)
