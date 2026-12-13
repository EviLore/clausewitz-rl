"""Paired strategy trials with adaptive allocation and disjoint audit streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.midgame.games import (OPTIONS, OUT as PREVIOUS, SITES, branch, cases,
                                    champion, collect, file, initialize, restore, result, validate)

OUT = Path("results/switch")
PER = 20
AUDIT = range(32, 36)


def panel():
    return [dict(campaign=c, site=s, split="test", seed=130000000+i*100000+j*1000+k)
            for i,c in enumerate(THEATER_ORDER) for j,s in enumerate(SITES) for k in range(PER)]


def subset(stage=None):
    return [(i,t) for i,t in enumerate(cases("train"))
            if i%10 < 6 and (stage is None or i//100 == stage)]


def split(i):
    return "fit" if i%10 < 4 else "calibration"


def seed(i, side, trial):
    return 140000000000 + 1000*i + 500*side + 10*trial


def path(root, i):
    return root / "trials" / f"{i:03}.json"


def scores(pairs):
    return np.array([[r["score"] for r in p] for p in pairs], dtype=float)


def estimate(q):
    d = np.r_[q[:,1]-q[:,0], 1., -1.]
    m, s = float(d.mean()), float(d.std()/np.sqrt(len(d)))
    return m, s, abs(m)/(abs(m)+s)


def extend(q):
    m,s,_ = estimate(q)
    return (len(q) in (8,16) and np.count_nonzero(q[:,0] != q[:,1]) >= 2
            and abs(m) < 2*s and abs(m)+s >= .08)


def match(env, i, side, trial):
    return [branch(champion(), env, side, seed(i, side, trial), op) for op in OPTIONS]


def generate(i, t, original):
    out = []
    for side,row in enumerate(original["rows"]):
        env = restore(t, row)
        if env.done:
            out.append(None)
            continue
        extra = [match(env, i, side, j) for j in range(4,8)]
        if split(i) == "fit":
            while extend(scores(row["pairs"]+extra)):
                n = len(extra)+4
                extra.extend(match(env, i, side, j) for j in range(n,2*n))
        audit = [match(env, i, side, j) for j in AUDIT] if split(i) == "fit" else []
        out.append(dict(image=row["image"], extra=extra, audit=audit))
    return dict(case=t, index=i, split=split(i), rows=out)


def check(i, t, original, data, replay=False):
    validate(t, original)
    if (data["case"] != t or data["index"] != i or data["split"] != split(i)
            or len(data["rows"]) != 2):
        raise ValueError("Incorrect map or partition")
    for side,(row,more) in enumerate(zip(original["rows"], data["rows"], strict=True)):
        if "early" in row:
            if more is not None:
                raise ValueError("Trial after early ending")
            continue
        pairs = row["pairs"]+more["extra"]
        n = 8
        while split(i) == "fit" and len(pairs) >= n and extend(scores(pairs[:n])):
            n *= 2
        if (more["image"] != row["image"] or len(pairs) != n
                or len(more["audit"]) != (4 if split(i) == "fit" else 0)):
            raise ValueError("Incorrect allocation")
        if replay:
            position = restore(t,row)
        for j,pair in [*enumerate(more["extra"],4), *enumerate(more["audit"],32)]:
            if len(pair) != 2 or any(r["score"] not in (0,.5,1) for r in pair):
                raise ValueError("Bad trial")
            if replay:
                for trial in pair:
                    env = deepcopy(position)
                    env.rng = np.random.default_rng(seed(i,side,j))
                    for a in trial["moves"]:
                        env.step(a)
                    if trial != dict(moves=trial["moves"], **result(env,side)):
                        raise ValueError("Trial did not replay")


def run(job):
    root, previous, mode, i, t = job
    if t["split"] == "test":
        return collect((root,t,mode))
    original = read(file(previous,t))
    dest = path(root,i)
    if mode == "verify" or (mode == "run" and dest.exists()):
        return check(i,t,original,read(dest),replay=True)
    validate(t,original)
    data = generate(i,t,original)
    check(i,t,original,data)
    if mode == "resimulate":
        if data != read(dest):
            raise ValueError("Different actor results")
    else:
        write(dest,data)


def records(root, previous, stage=None):
    for i,t in subset(stage):
        data, old = read(path(root,i)), read(file(previous,t))
        check(i,t,old,data)
        for side,more in enumerate(data["rows"]):
            if more:
                row = old["rows"][side]
                yield 2*i+side, t, row, scores(row["pairs"]+more["extra"]), scores(more["audit"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("train","test","both"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PREVIOUS)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--mode", choices=("run","verify","resimulate"), default="run")
    args = cli.parse_args()
    for folder in ("trials","test"):
        (args.root/folder).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for name, tasks in (("train",subset()), ("test",list(enumerate(panel())))):
            if args.task not in (name,"both"):
                continue
            jobs = [(args.root,args.previous,args.mode,i,t) for i,t in tasks]
            for n,_ in enumerate(pool.map(run,jobs),1):
                if n%10 == 0:
                    print(name,n,flush=True)
