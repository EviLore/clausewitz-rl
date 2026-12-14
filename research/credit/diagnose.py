"""Restore frozen checkpoints, then compare ten moves and cross the two opening choices."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic, sleep

from clausewitz.llm.route_report import read
from research.credit.panel import OUT, PRIOR, SIZES, position, task
from research.credit.paths import endings, play
from research.direct.arena import file
from research.direct.games import CHAMPION, initialize
from research.direct.play import activate, save_or_check
from research.value.policy import PARENT, model

STAGES = tuple("stage" + str(i) for i in range(1, 7))
FROZEN = ("guided", *STAGES, "disabled", "calibrated", "guided_then_combined")
CONTROLS = ("guided_then_champion", "combined_then_champion")
N = 10


def config(root, k, name):
    """For crossed paths force the saved first choice. The other nine decisions vary."""
    source = "guided" if name.startswith("guided_then") else STAGES[-1]
    mode = name if name in ("disabled", "calibrated") else "raw"
    count = N
    first = None
    if name in CONTROLS or name == "guided_then_combined":
        original = read(file(root / "paths", source, k))["path"]
        if original["moves"]:
            first = original["moves"][0]
        count = N - 1
        if name in CONTROLS:
            mode = "champion"
    return dict(n=count, forced=first, mode=mode, fit=read(root / "calibration.json")["coefficients"])


def identity(previous, name):
    if name == "guided":
        return PARENT
    if name in CONTROLS:
        return CHAMPION
    st = STAGES.index(name) if name in STAGES else 5
    return read(previous / "combined" / "lock.json")["stages"][st]["hash"]


def infer(root, previous, verify):
    policy, _ = model()
    clock = monotonic()
    last = None
    for name in FROZEN:
        sha = identity(previous, name)
        if sha != last and name != "guided":
            st = STAGES.index(name) if name in STAGES else 5
            if sha != activate(policy, previous, "combined", st):
                raise ValueError("Incorrect checkpoint")
        last = sha
        for k in range(SIZES["test"]):
            dest = file(root / "paths", name, k)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if verify and not dest.exists():
                raise FileNotFoundError(dest)
            if not verify and dest.exists():
                continue
            deadline = monotonic() + 900
            while not file(root, "test", k).exists():
                if monotonic() > deadline:
                    raise TimeoutError(k)
                sleep(3)
            row, env = position(root, "test", k)
            _, path = play(env, row["start"]["task"], k % 2, policy, **config(root, k, name))
            save_or_check(dest, dict(weights=sha, path=path))
            if k % 8 == 7:
                print(name, k + 1, round(monotonic() - clock), flush=True)


def finish(job):
    root, previous, mode, k, name = job
    row, env = position(root, "test", k)
    t = task("test", k)
    dest = file(root / "endings", name, k)
    record = file(root / "paths", name, k)
    saved = read(dest) if mode == "verify" else None
    make = name in CONTROLS and mode != "verify"
    data = None if make else read(record)
    state, path = play(
        env, t, k % 2, None, saved=None if make else data["path"], **config(root, k, name)
    )
    entry = dict(weights=identity(previous, name), path=path)
    if make and mode == "finish":
        save_or_check(record, entry)
    elif entry != read(record):
        raise ValueError("Different controller")
    games = endings(state, t, k % 2, saved)
    if mode == "finish":
        save_or_check(dest, games)
    elif read(dest) != games:
        raise ValueError("Changed endings")


def complete(root, previous, mode, workers):
    jobs = []
    for name in (*FROZEN, *CONTROLS):
        for k in range(SIZES["test"]):
            if mode == "finish":
                file(root / "paths", name, k).parent.mkdir(parents=True, exist_ok=True)
                file(root / "endings", name, k).parent.mkdir(parents=True, exist_ok=True)
                if file(root / "endings", name, k).exists():
                    continue
            jobs.append((root, previous, mode, k, name))
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        last = monotonic()
        while jobs:
            ready = [
                j
                for j in jobs
                if mode != "finish"
                or file(root / "paths", j[4] if j[4] not in CONTROLS else STAGES[-1], j[3]).exists()
            ]
            if ready:
                for j, _ in zip(ready, pool.map(finish, ready), strict=True):
                    jobs.remove(j)
                print("remaining", len(jobs), flush=True)
                last = monotonic()
            elif monotonic() - last > 900:
                raise TimeoutError("No new records")
            else:
                sleep(6)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("infer", "recompute", "finish", "verify", "resimulate"))
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PRIOR)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    initialize()
    if args.mode in ("infer", "recompute"):
        infer(args.root, args.previous, args.mode == "recompute")
    else:
        complete(args.root, args.previous, args.mode, args.workers)
