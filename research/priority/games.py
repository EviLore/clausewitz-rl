"""Fresh evaluation maps and a disjoint, training-position audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np

from clausewitz.doctrine import THEATER_ORDER
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.midgame.features import extract
from research.midgame.games import (DRAWS, OPTIONS, SITES, branch, cases, champion, collect, file,
                                    initialize, restore, result, stream, validate)
from research.midgame.games import OUT as PRIOR

OUT = Path("results/priority")
PER = 20
AUDIT = (4, 5)


def panel():
    return [dict(split="test", campaign=c, site=s, seed=100000000+100000*i+1000*j+n)
            for i, c in enumerate(THEATER_ORDER) for j, s in enumerate(SITES) for n in range(PER)]


def audit_path(root, case):
    return root / "audit" / f"{case['seed']}.json"


def audit_job(job):
    root, previous, case, mode = job
    original = read(file(previous, case))
    validate(case, original)
    path = audit_path(root, case)
    verify = mode == "verify" or (mode == "run" and path.exists())
    saved = read(path) if verify else None
    rows = []
    for s, row in enumerate(original["rows"]):
        position = restore(case, row)
        if position.done:
            rows.append(None)
            continue
        pairs = []
        for k, draw in enumerate(AUDIT):
            seed = stream(case, s, draw)
            pair = []
            for h, option in enumerate(OPTIONS):
                if verify:
                    env = deepcopy(position)
                    env.rng = np.random.default_rng(seed)
                    moves = saved["rows"][s][k][h]["moves"]
                    for move in moves:
                        env.step(move)
                    trial = dict(moves=moves, **result(env, s))
                else:
                    trial = branch(champion(), position, s, seed, option)
                pair.append(trial)
            pairs.append(pair)
        rows.append(pairs)
    record = dict(case=case, draws=list(AUDIT), options=list(OPTIONS), rows=rows)
    if verify or mode == "resimulate":
        if record != (saved if verify else read(path)):
            raise ValueError("Audit replay failed")
    else:
        write(path, record)


def run(args):
    if args.task == "features":
        extract(args.root, "test", args.follow, panel())
        return
    (args.root / args.task).mkdir(exist_ok=True, parents=True)
    if args.task == "audit":
        assert min(AUDIT) >= DRAWS["train"]
        worker = audit_job
        tasks = [(args.root, args.previous, t, args.mode) for t in cases("train")]
    else:
        worker = collect
        tasks = [(args.root, t, args.mode) for t in panel()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for i, _ in enumerate(pool.map(worker, tasks), 1):
            if i % 80 == 0:
                print(i, args.task, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("test", "audit", "features"))
    cli.add_argument("--mode", choices=("run", "verify", "resimulate"), default="run")
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PRIOR)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--follow", action="store_true")
    args = cli.parse_args()
    start = perf_counter()
    run(args)
    print(args.task, args.mode, "elapsed seconds", perf_counter()-start)
