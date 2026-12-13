"""Exploratory one-move value of overriding the teacher's unoccupied pick."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from clausewitz.game import HOLD
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.direct.arena import file
from research.direct.games import initialize, legal, rollout
from research.transfer.games import opening, tasks
from research.transfer.learn import OUT

N = 16


def compare(job):
    root, mode, k = job
    folder = root / "new"
    task = tasks("new")[k // 2]
    saved = read(file(folder, "starts", k))
    env = opening(folder, k, task, k % 2, saved)
    if env.done:
        return
    rival = env.legal_masks()[1]
    teacher = legal(env)[int(np.argmax(saved["teacher"]))]
    student = read(file(folder, "guided", k))["moves"][0]
    if (teacher != HOLD and rival[teacher]) or student == HOLD or not rival[student]:
        return
    stream = dict(task, seed=240000000 + k)
    path = file(root, "alternatives", k)
    recorded = read(path) if mode == "verify" else None
    data = dict(k=k, teacher=teacher, guided=student)
    for name in ("teacher", "guided"):
        data[name + "_games"] = [
            rollout(
                env,
                stream,
                k % 2,
                j,
                action=data[name],
                stored=recorded[name + "_games"][j] if recorded else None,
            )
            for j in range(N)
        ]
    if mode == "run":
        write(path, data)
    elif data != read(path):
        raise ValueError("Different replay")
    return k


def summary(root, keys):
    differences = []
    for k in keys:
        row = read(file(root, "alternatives", k))
        differences.append(
            [np.mean([r["score"] for r in row[name + "_games"]]) for name in ("teacher", "guided")]
        )
    scores = np.array(differences)
    d = scores[:, 1] - scores[:, 0]
    return dict(
        keys=keys,
        teacher=float(scores[:, 0].mean()),
        guided=float(scores[:, 1].mean()),
        better=int((d > 0).sum()),
        worse=int((d < 0).sum()),
        same=int((d == 0).sum()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "verify", "resimulate"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.mode == "run":
        (args.root / "alternatives").mkdir(exist_ok=True)
    jobs = [(args.root, args.mode, k) for k in range(len(tasks("new")) * 2)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        keys = []
        for k in pool.map(compare, jobs):
            if k is not None:
                keys.append(k)
                print(k, len(keys), flush=True)
    result = summary(args.root, keys)
    print(result)
    target = args.root / "alternatives" / "summary.json"
    if args.mode == "run":
        write(target, result)
    elif read(target) != result:
        raise ValueError("Different summary")
