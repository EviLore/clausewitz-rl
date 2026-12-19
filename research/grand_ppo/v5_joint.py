"""Freeze budgeted Waterloo searches before simulating any evaluation games."""

import argparse
import hashlib
from itertools import product
from pathlib import Path

from .v5_joint_grid import (
    ARCHIVE,
    BLOCKS,
    PLANS,
    check_panels,
    grid_jobs,
    load,
    margin,
    packed,
    points,
    provenance,
    simulate,
    validate_controls,
    validate_games,
    write_new,
)
from .v5_joint_search import BUDGET, METHODS, trace

RULES = ("ranked", "points_only")
REPEATS = 4
SCHEMA = "v5_joint_v1"


def quality(rows):
    return (sum(map(points, rows)), sum(map(margin, rows)), sum(int(g["standing"]) for g in rows))


def plan_id(pair):
    return pair[0] * 6 + pair[1]


def fixed_plans(rows):
    # Both choices use the complete training grid, outside the search budget.
    def best(axes):
        choices = range(6) if len(axes) == 1 else PLANS
        return max(
            choices,
            key=lambda p: quality(
                [g for g in rows if tuple(g[k] for k in axes) == (p if isinstance(p, tuple) else (p,))]
            ),
        )

    return {
        "exhaustive": plan_id(best(("farm", "defense"))),
        "marginal": plan_id((best(("farm",)), best(("defense",)))),
    }


def draws():
    for start, first, rep in product(PLANS, range(2), range(REPEATS)):
        yield start, first, (plan_id(start) * 2 + first) * REPEATS + rep + 12901


def freeze(data, rules=RULES):
    check_panels()
    validate_controls(data["controls"])
    validate_games(data["planning"], grid_jobs())
    if data["files"] != provenance():
        raise ValueError("Wrong engine or game adapter")
    records = {rule: {m: [] for m in METHODS} for rule in rules}
    for block in BLOCKS:
        grid = {
            pair: quality(
                [r for r in data["planning"] if r["seed"] in block and (r["farm"], r["defense"]) == pair]
            )
            for pair in PLANS
        }
        for rule, method in product(rules, METHODS):
            runs = []
            for start, first, rng in draws():
                # The agent receives scores for requested pairs only. No extra evaluation
                # for choosing the winner, whose index is stored after the seven queries.
                scores = {}

                def query(pair, scores=scores, grid=grid, rule=rule):
                    if pair in scores or len(scores) >= BUDGET:
                        raise ValueError("Over budget or duplicate query")
                    value = grid[pair]
                    scores[pair] = {
                        "ranked": value,
                        "points_only": value[:1],
                        "margin": value[:2],
                        "standing": value[::2],
                    }[rule]
                    return scores[pair]

                path = trace(method, start, rng, first, query)
                if list(scores) != path or len(path) != BUDGET:
                    raise ValueError("Query record disagrees with search")
                runs.append([*(plan_id(p) for p in path), plan_id(max(scores, key=scores.get))])
            records[rule][method].append(runs)
    return {
        "schema": SCHEMA,
        "planning_sha256": hashlib.sha256(packed(data)).hexdigest(),
        "fixed": fixed_plans(data["planning"]),
        "traces": records,
    }


def confirm(data, locked):
    if freeze(data) != locked:
        raise ValueError("Selection differs from training-only replay")
    return hashlib.sha256(packed(locked)).hexdigest()


def run(folder, archive, workers):
    source = folder / "planning.gz"
    frozen = folder / "choices.gz"
    if archive.exists():
        raise FileExistsError(archive)
    data = load(source)
    if not frozen.exists():
        write_new(frozen, freeze(data))
    locked = load(frozen)
    digest = confirm(data, locked)
    print("Frozen choices", digest, flush=True)
    transfer = simulate(grid_jobs(transfer=True), workers)
    if data["files"] != provenance() or data != load(source) or locked != load(frozen):
        raise ValueError("Inputs changed during transfer")
    write_new(archive, {"data": data, "choices": locked, "choices_sha256": digest, "transfer": transfer})
    print("Archived", len(transfer), "evaluation games", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--archive", default=ARCHIVE, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.folder, args.archive, args.workers)
