"""Course extension. Compare all legal first moves on one fitting board after training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.midgame.games import (actors, cases, champion, file, initialize, restore,
                                    result, run)
from research.switch.games import OUT, PREVIOUS, records, split

INDEX, SIDE = 31, 1
HALF = 32
TASK = cases("train")[INDEX]


def position(previous):
    row = read(file(previous,TASK))["rows"][SIDE]
    return restore(TASK,row)


def seed(j):
    return 150100000000 + 10*j


def simulate(job):
    previous,j = job
    start = position(previous)
    start.rng = np.random.default_rng(seed(j))
    plays = {}
    for move in np.flatnonzero(start.action_mask()):
        env = deepcopy(start)
        env.step(move)
        # Each legal action gets identical starting streams for both continuation actors.
        moves = run(env,SIDE,actors(champion(),seed(j),"center"))
        plays[str(move)] = dict(moves=moves,**result(env,SIDE))
    return plays


def collect(previous,workers):
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        plays = list(pool.map(simulate,[(previous,j) for j in range(2*HALF)]))
    return dict(task=TASK,side=SIDE,plays=plays)


def scores(previous,data,replay=False):
    start = position(previous)
    keys = [str(x) for x in np.flatnonzero(start.action_mask())]
    if data["task"]!=TASK or data["side"]!=SIDE or len(data["plays"])!=2*HALF:
        raise ValueError("Unexpected example or trial count")
    values = {k:[] for k in keys}
    for j,plays in enumerate(data["plays"]):
        if set(plays)!=set(keys):
            raise ValueError("Incomplete action set")
        for key,trial in plays.items():
            if trial["score"] not in (0,.5,1):
                raise ValueError("Bad score")
            if replay:
                env = deepcopy(start)
                env.rng = np.random.default_rng(seed(j))
                env.step(int(key))
                for action in trial["moves"]:
                    env.step(action)
                if trial != dict(moves=trial["moves"],**result(env,SIDE)):
                    raise ValueError("Action did not replay")
            values[key].append(trial["score"])
    return values


def coverage(root,previous):
    counts, same = [], 0
    for k,t,row,_,_ in records(root,previous):
        if split(k//2)=="fit":
            counts.append(int(restore(t,row).action_mask().sum()))
            keep,swap = row["pairs"][0]
            same += int(keep["moves"][0]==swap["moves"][0])
    return dict(positions=len(counts),same=same,
                legal=np.percentile(counts,[0,25,50,75,100]).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=OUT)
    cli.add_argument("--previous",type=Path,default=PREVIOUS)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--mode",choices=("run","verify","resimulate"),default="run")
    args = cli.parse_args()
    dest = args.root/"choices.json"
    if args.mode=="run":
        if dest.exists():
            raise FileExistsError(dest)
        write(dest,collect(args.previous,args.workers))
    data = read(dest)
    if args.mode=="resimulate" and collect(args.previous,args.workers)!=data:
        raise ValueError("Different action trajectories")
    print(coverage(args.root,args.previous))
    for key,q in scores(args.previous,data,replay=True).items():
        print(key,sum(q[:HALF])/HALF,sum(q[HALF:])/HALF)
