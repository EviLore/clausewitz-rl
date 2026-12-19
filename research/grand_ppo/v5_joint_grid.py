"""Generate matched campaign grids on the two disjoint Waterloo training panels."""

import argparse
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
)

HERE = Path(__file__).parent.resolve()
ENGINE = HERE.parents[1] / "docs" / "grand"
GAME = HERE / "v5_joint_game.cjs"
OPENINGS = HERE / "results_v5_openings.json.gz"
ARCHIVE = HERE / "results_v5_joint.json.gz"
PLANS = tuple(product(range(6), repeat=2))
BLOCKS = tuple(tuple(range(s, s + 4)) for s in range(114841, 114865, 4))
PLANNING = tuple(i for block in BLOCKS for i in block)
TRANSFER = tuple(range(114881, 114913))
OPPONENTS = ("staff", "late")
REFERENCE = (4, 3)


def check_panels():
    assert_disjoint_panels(
        plan=PLANNING,
        transfer=TRANSFER,
        dev=DEV_EVAL_SEEDS,
        locked=LOCKED_TEST_SEEDS,
        prior=range(114001, 114837),
    )
    if not all(100001 <= seed < 115000 for seed in PLANNING + TRANSFER):
        raise ValueError("Outside training allocation")


def provenance():
    paths = [ENGINE / (s + ".js") for s in ("engine", "cohesion", "logistics", "atlas", "waterloo")] + [
        GAME
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def packed(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def write_new(path, data):
    with path.open("xb") as out:
        out.write(gzip.compress(packed(data), mtime=0))


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def _batch(jobs, game):
    js = """const {play} = require(process.argv[1]);
    const jobs=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    for(const job of jobs) console.log(JSON.stringify(play(...job)));"""
    proc = subprocess.run(
        ["node", "-e", js, str(game)], input=packed(jobs), stdout=subprocess.PIPE, check=True
    )
    return [json.loads(line) for line in proc.stdout.splitlines()]


def run_jobs(jobs, workers, game):
    if workers < 1:
        raise ValueError("Expected positive worker count")
    # Spread adjacent plans across workers to balance short and long campaigns.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(
            pool.map(
                lambda part: _batch(part, game),
                [jobs[i::workers] for i in range(min(workers, len(jobs)))],
            )
        )
    if sum(map(len, parts)) != len(jobs):
        raise ValueError("Wrong number of simulation results")
    rows = [parts[i % workers][i // workers] for i in range(len(jobs))]
    return rows


def simulate(jobs, workers):
    rows = run_jobs(jobs, workers, GAME)
    validate_games(rows, jobs)
    return rows


def points(g):
    return {0: 1, 1: 0, -1: 0.5}[g["winner"]]


def margin(g):
    return g["own"] - g["opp"]


def validate_games(rows, jobs):
    starts = {}
    if len(rows) != len(jobs):
        raise ValueError("Missing grid games")
    for g, job in zip(rows, jobs, strict=True):
        key = tuple(g[k] for k in ("seed", "opponent", "farm", "defense"))
        if key != tuple(job):
            raise ValueError("Wrong game or reordered grid")
        if len(g["handoff"]) != 64 or starts.setdefault(key[:2], g["handoff"]) != g["handoff"]:
            raise ValueError("Unmatched turn-4 view")
        t = g["turns"]
        if not (
            g["openingOrders"] == 8
            and 4 <= t <= 108
            and 0 <= g["laterOrders"] <= 4 * (t - 3)
            and (key[2:] != (0, 0) or g["laterOrders"] == 0)
        ):
            raise ValueError("Bad order budget or terminal record")
        validate_result(g)


def validate_result(g):
    if not (
        type(g["standing"]) is bool
        and type(g["oppStanding"]) is bool
        and type(g["winner"]) is int
        and 0 <= g["own"] <= 9
        and 0 <= g["opp"] <= 9
    ):
        raise ValueError("Invalid terminal record")
    delta = int(g["standing"]) - int(g["oppStanding"])
    if g["standing"] and g["oppStanding"]:
        delta = margin(g)
    if g["winner"] != (0 if delta > 0 else 1 if delta < 0 else -1):
        raise ValueError("Winner disagrees with standing or score")


def controls():
    runs = load(OPENINGS)["runs"]
    return [
        ((g["seed"], "staff", *pair), g)
        for name, pair in (("persist", (0, 0)), ("cycle", REFERENCE))
        for g in runs[name]["games"]
        if g["opening"] == "both"
    ]


def validate_controls(rows):
    old = controls()
    validate_games(rows, [job for job, _ in old])
    mapping = {
        "own": "own_score",
        "opp": "opp_score",
        "standing": "standing",
        "turns": "turns",
        "openingOrders": "opening_orders",
        "laterOrders": "later_orders",
    }
    for g, (_, ref) in zip(rows, old, strict=True):
        if any(g[k] != ref[v] for k, v in mapping.items()) or 2 * points(g) - 1 != ref["reward"]:
            raise ValueError(f"Archived control disagrees on {g['seed']}")


def grid_jobs(transfer=False):
    return [
        (s, o, *p)
        for s in (TRANSFER if transfer else PLANNING)
        for o in (OPPONENTS if transfer else ("staff",))
        for p in PLANS
    ]


def plan(folder, workers):
    check_panels()
    path = folder / "planning.gz"
    if path.exists():
        raise FileExistsError(path)
    files = provenance()
    replay = simulate([job for job, _ in controls()], workers)
    validate_controls(replay)
    print("Verified", len(replay), "archived games", flush=True)
    rows = simulate(grid_jobs(), workers)
    if files != provenance():
        raise ValueError("Simulation code changed during collection")
    write_new(path, {"files": files, "controls": replay, "planning": rows})
    print("Completed", len(rows), "planning games", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    plan(args.folder, args.workers)
