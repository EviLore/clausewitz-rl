"""Check the history study's disjoint streams, intervention rotation and dispatch."""

from collections import Counter
from itertools import product

import pytest

from research.grand_ppo import v5_adapt_grid as grid
from research.grand_ppo import v5_memory_grid as memory


@pytest.fixture(scope="module")
def jobs():
    return memory.streams()


def test_fresh_single_draw_panels(jobs):
    assert memory.FITS == {"a": 211, "b": 307}
    assert Counter(j["split"] for j in jobs) == {"a": 60, "b": 60, "transfer": 216}
    assert all(j["draw"] == 0 for j in jobs)
    seeds = {j[k] for j in jobs for k in ("seed", "futureSeed")}
    assert min(seeds) >= 1_000_000 and len(seeds) == 2 * len(jobs)
    for path in (grid.ARCHIVE, memory.LATE):
        prior = grid.load(path)["frozen"]["design"]["jobs"]
        assert seeds.isdisjoint(j[k] for j in prior for k in ("seed", "futureSeed"))


def test_stream_validation_rejects_cross_panel_aliases_and_missing_draws(jobs):
    with pytest.raises(ValueError, match="count"):
        grid.check_streams(jobs[:-1], memory.SPLITS)
    for mutation in (
        {"seed": jobs[0]["futureSeed"]},
        {"futureSeed": jobs[0]["seed"]},
        {"futureSeed": 999_999},
        {"draw": 1},
    ):
        with pytest.raises(ValueError):
            grid.check_streams([*jobs[:-1], {**jobs[-1], **mutation}], memory.SPLITS)


def test_rotation_and_held_out_opponents(jobs):
    plans = memory.design(jobs)["plans"]
    earlier = grid.load(grid.ARCHIVE)["frozen"]["design"]["plans"]
    assert plans["a"] == plans["b"] == earlier["a"] == earlier["b"]
    starts, ends = (39, 45, 46), (49, 54, 55)
    rosters = ([3, 7], [3, 5, 6], [3, 4, 5, 7])
    for panel in earlier.values():
        for opening in panel:
            for name in grid.NAMES[2::2]:
                plan = opening[name]
                assert plan["corps"] not in rosters
                assert plan["from"] not in starts and plan["until"] not in ends
    counts = [Counter() for _ in rosters]
    for opening in plans["transfer"]:
        assert tuple(opening) == grid.NAMES
        assert opening["quiet"] == {"corps": [], "from": None, "until": None}
        assert sorted(opening[k]["from"] for k in grid.NAMES[2::2]) == list(starts)
        assert sorted(opening[k]["until"] for k in grid.NAMES[2::2]) == list(ends)
        for i, roster in enumerate(rosters):
            temporary = opening[f"t{i}"]
            assert temporary["corps"] == roster
            assert opening[f"s{i}"] == {**temporary, "until": None}
            counts[i][temporary["from"], temporary["until"]] += 1
    assert all(c == dict.fromkeys(product(starts, ends), 24) for c in counts)
    with pytest.raises(ValueError, match="Unknown split"):
        memory.plans("unknown", 0)


def test_collect_and_validate_use_new_transfer_schedule(jobs, monkeypatch):
    panel = [j for j in jobs if j["split"] == "transfer"]
    clock = grid.clock()
    # Stand in for an undelivered order with an unchanged archived quiet branch.
    branch = grid.load(grid.ARCHIVE)["transfer"][0]["branches"]["quiet"]

    def run(requests, workers, game):
        assert workers == 3 and game == grid.GAME
        assert requests == [
            (j["seed"], j["futureSeed"], memory.plans("transfer", i), clock) for i, j in enumerate(panel)
        ]
        return [dict(j, branches={k: branch.copy() for k in grid.NAMES}) for j in panel]

    monkeypatch.setattr(grid, "run_jobs", run)
    rows = memory.collect(jobs, "transfer", 3)
    # First opening's last formation may diverge only on the turn-56 report.
    last = rows[0]["branches"]["t2"]
    last["history"] = [frame.copy() for frame in branch["history"]]
    last["history"][55][0] += 1
    memory.validate(rows, jobs, "transfer")
    last["history"][54][0] += 1
    with pytest.raises(ValueError, match="before release"):
        memory.validate(rows, jobs, "transfer")
    last["history"][54] = branch["history"][54]
    last["engaged"] = [6]  # In the previous transfer roster, absent in this one.
    with pytest.raises(ValueError, match="intervention"):
        memory.validate(rows, jobs, "transfer")
