"""Sensitivity to the single intervening environment and rival draw, on the same boards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from clausewitz.llm.route_report import read
from research.credit.diagnose import CONTROLS, STAGES, N, identity
from research.credit.panel import OUT, PRIOR, SIZES, position, task
from research.credit.paths import endings, play, score
from research.direct.arena import file
from research.direct.games import initialize, legal, seed
from research.direct.play import activate, save_or_check
from research.transfer.learn import signature, view
from research.value.policy import model, query

REPEATS = 3
LAST = STAGES[-1]
CROSS = (*CONTROLS, "guided_then_combined", LAST)


def path(root, j, k):
    return file(root / "repeat", str(j), k)


def setup(root, j, k):
    _, env = position(root, "test", k)
    t = task("test", k)
    t["seed"] = 330000000 + 100 * j + k // 2
    env.rng = np.random.default_rng(seed(t, k % 2, 1))
    moves = [read(file(root / "paths", n, k))["path"]["moves"][0] for n in ("guided", LAST)]
    return t, env, moves


def record(root, j, k, paths, sha, saved=None):
    t, env, moves = setup(root, j, k)
    out = []
    for i, name in enumerate(CROSS):
        old = saved["branches"][i] if saved else None
        prior = old["path"] if old else (paths[i - 2] if i >= 2 else None)
        state, p = play(
            env,
            t,
            k % 2,
            None,
            N - 1,
            forced=moves[i % 2],
            mode="champion" if name in CONTROLS else "raw",
            saved=prior,
        )
        games = endings(state, t, k % 2, old["games"] if old else None)
        out.append(dict(path=p, games=games))
    row = dict(stream=t["seed"], weights=sha, branches=out)
    if saved is not None and saved != row:
        raise ValueError("Changed repeat")
    if moves[0] == moves[1] and (out[0] != out[1] or out[2] != out[3]):
        raise ValueError("Broken pairing")
    return row


def run(root, previous, workers, recompute):
    clock = monotonic()
    policy, _ = model()
    sha = activate(policy, previous, "combined", len(STAGES) - 1)
    if sha != identity(previous, LAST):
        raise ValueError("Wrong follow-up weights")
    cache = {}

    def predict(policy, env):
        key = signature(env, view(env, "guided")), tuple(legal(env))
        if key not in cache:
            cache[key] = query(policy, env)
        return cache[key]

    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for j in range(REPEATS):
            jobs = []
            for k in range(SIZES["test"]):
                dest = path(root, j, k)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and not recompute:
                    continue
                if recompute and not dest.exists():
                    raise FileNotFoundError(dest)
                t, env, moves = setup(root, j, k)
                paths = [play(env, t, k % 2, policy, N - 1, forced=m, predict=predict)[1] for m in moves]
                jobs.append((dest, pool.submit(record, root, j, k, paths, sha)))
                while jobs and (jobs[0][1].done() or k == SIZES["test"] - 1):
                    dest, f = jobs.pop(0)
                    save_or_check(dest, f.result())
                if k % 8 == 7:
                    print("draw", j + 1, k + 1, len(cache), round(monotonic() - clock), flush=True)
            for dest, f in jobs:
                save_or_check(dest, f.result())


def verify(root):
    sha = read(root / "calibration.json")["checkpoint"]
    draws = []
    for j in range(REPEATS):
        rows = []
        for k in range(SIZES["test"]):
            r = record(root, j, k, None, sha, read(path(root, j, k)))
            rows.append([score(b["games"]) for b in r["branches"]])
        draws.append(np.array(rows).T)
    return np.array(draws)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--previous", type=Path, default=PRIOR)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--recompute", action="store_true")
    args = cli.parse_args()
    initialize()
    run(args.root, args.previous, args.workers, args.recompute)
