"""Fresh matched turn-three starts, exhaustive calibration outcomes and locked training candidates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from clausewitz.maps import TRANSFER_SITES
from research.direct.arena import file
from research.direct.games import SITES, THEATER_ORDER, initialize, legal
from research.transfer.learn import teacher
from research.value.analysis import probes
from research.value.games import OUT as PRIOR
from research.value.games import means, start, trial

OUT = Path("results/credit")
SIZES = {"test": 32, "train": 24, "arena": 16}
DRAWS = 4
DEPTHS = (1, 3, 10)
ARMS = ("champion_target", "qwen_target")
PLAYERS = ("champion", "guided", *ARMS)


def task(split, k):
    if k not in range(SIZES[split]):
        raise ValueError(k)
    j = k // 2
    if split == "test":
        c, s, b = j // 4, SITES[(0, 2, 4, 7)[j % 4]], 300000000
    elif split == "train":
        c, s, b = j % 4, SITES[(j + j // 4) % len(SITES)], 310000000
    else:
        c, s, b = j // 2, TRANSFER_SITES[8 + j % 2], 320000000
    return dict(split=split, campaign=THEATER_ORDER[c], site=s, seed=b + j, greedy=False)


def position(root, split, k):
    row = read(file(root, split, k))
    _, env = start(task(split, k), k % 2, row["start"])
    return row, env


def scale(x):
    return np.log(np.clip(x, 1e-6, 1 - 1e-6) / np.clip(1 - np.array(x), 1e-6, 1))


def adjust(x, fit):
    return 1 / (1 + np.exp(-np.clip(fit[0] + fit[1] * scale(x), -50, 50)))


def fit_link(values, y):
    # Monotone logistic recalibration, intercept-only if the fitted slope is negative.
    x = np.column_stack([np.ones(len(values)), scale(values)])
    beta = np.zeros(2)
    for _ in range(40):
        p = adjust(values, beta)
        step = np.linalg.solve(x.T @ ((p * (1 - p))[:, None] * x) + 1e-6 * np.eye(2), x.T @ (p - y))
        beta -= step
        if np.linalg.norm(step) < 1e-10:
            break
    return [float(scale(np.mean(y))), 0.0] if beta[1] < 0 else beta.tolist()


def calibrate(previous):
    pred = read(file(previous / "predictions", "combined", 6))
    if pred["weights"] != read(previous / "combined" / "lock.json")["stages"][-1]["hash"]:
        raise ValueError("Incorrect source checkpoint")
    x, y = [], []
    for (_, r), row in zip(probes(previous), pred["rows"], strict=True):
        if not row:
            continue
        if row["actions"] != r["actions"]:
            raise ValueError("Different calibration actions")
        x.extend(row["values"])
        y.extend(means(r["trials"]))
    return dict(coefficients=fit_link(x, np.array(y)), count=len(x), checkpoint=pred["weights"])


def sample(job):
    root, split, k, mode = job
    dest = file(root, split, k)
    saved = read(dest) if mode == "verify" else None
    t, side = task(split, k), k % 2
    row, env = start(t, side, None if saved is None else saved["start"])
    actions = [] if env.done else legal(env)
    out = dict(start=row, actions=actions)
    if split == "test":
        out["trials"] = [
            [
                trial(env, t, side, j, a, None if saved is None else saved["trials"][i][j])
                for j in range(DRAWS)
            ]
            for i, a in enumerate(actions)
        ]
    elif actions:
        out["teacher"] = teacher(env) if saved is None else saved["teacher"]
        if (
            len(out["teacher"]) != len(actions)
            or min(out["teacher"]) < 0
            or not np.isclose(sum(out["teacher"]), 1)
        ):
            raise ValueError("Bad teacher")
    if mode == "run":
        write(dest, out)
    elif read(dest) != out:
        raise ValueError("Different position or trial")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "verify", "resimulate"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PRIOR)
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    initialize()
    for s in ("train", "test"):
        (args.root / s).mkdir(parents=True, exist_ok=True)
    cal = calibrate(args.previous)
    print(cal, flush=True)
    if args.mode == "run":
        write(args.root / "calibration.json", cal)
    elif read(args.root / "calibration.json") != cal:
        raise ValueError("Different calibration")
    jobs = [(args.root, s, i, args.mode) for s in ("train", "test") for i in range(SIZES[s])]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for i, _ in enumerate(pool.map(sample, jobs), 1):
            print(i, flush=True)
