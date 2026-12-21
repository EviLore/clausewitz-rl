"""Verify matched training substitutions and the independent withdrawal-date panel."""

from collections import Counter, defaultdict
from itertools import product

import pytest

from research.grand_ppo import v5_adapt_grid as grid
from research.grand_ppo import v5_exposure_grid as exposure


@pytest.fixture(scope="module")
def jobs():
    return exposure.streams()


def test_new_openings_and_futures_are_disjoint_from_all_prior_panels(jobs):
    assert exposure.FITS == {"a": 401, "b": 503}
    assert Counter(j["split"] for j in jobs) == {"a": 96, "b": 96, "transfer": 432}
    assert all(j["draw"] == 0 for j in jobs)
    seeds = {j[k] for j in jobs for k in ("seed", "futureSeed")}
    assert min(seeds) >= 1_000_000 and len(seeds) == 2 * len(jobs)
    for archive in (grid.ARCHIVE, exposure.LATE, exposure.MEMORY):
        earlier = grid.load(archive)["frozen"]["design"]["jobs"]
        assert seeds.isdisjoint(j[k] for j in earlier for k in ("seed", "futureSeed"))


def test_mixed_curriculum_reuses_all_but_balanced_temporary_substitutions(jobs):
    design = exposure.design(jobs)
    names = ("quiet", "s0", "t0", "s1", "t1", "s2", "t2")
    assert tuple(design["training_order"]) == names
    assert design["plans"]["a"] == design["plans"]["b"]
    counts = defaultdict(Counter)
    rosters = ((3, 4), (4, 5, 6), (3, 4, 5, 6, 7))
    for i, plans in enumerate(design["plans"]["a"]):
        row = {"branches": plans}
        standard = exposure.training_branches(row, "standard")
        mixed = exposure.training_branches(row, "mixed")
        assert len(standard) == len(mixed) == 7
        assert standard == list(grid.plans("a", i).values())
        # Every simulated branch must enter at least one curriculum, including
        # unchanged withdrawals shared by both. New branches change only the date.
        assert {id(v) for v in standard + mixed} == {id(v) for v in plans.values()}
        for name, original, changed in zip(names, standard, mixed, strict=True):
            assert original is plans[name]
            if not name.startswith("t"):
                assert original is changed
                continue
            if changed["until"] == original["until"]:
                assert changed is original
            else:
                assert changed is plans[name + "_late"]
            assert changed == {**original, "until": changed["until"]}
            cell = tuple(original["corps"]), original["from"], original["until"]
            counts[cell][changed["until"]] += 1
    assert set(counts) == set(product(rosters, (41, 43), (48, 52)))
    for (_, _, early), replacements in counts.items():
        assert replacements == {early: 12, 54: 6, 55: 6}
    with pytest.raises(ValueError, match="curriculum"):
        exposure.training_branches(row, "unknown")


def test_transfer_crosses_each_roster_and_start_with_all_three_withdrawals(jobs):
    design = exposure.design(jobs)
    assert tuple(design["transfer_order"]) == ("quiet", "s0", "t0_50", "t0_54", "t0_55")
    cells = Counter()
    for plans in design["plans"]["transfer"]:
        assert tuple(plans) == exposure.TRANSFER
        assert plans["quiet"] == {"from": None, "until": None, "corps": []}
        held = plans["s0"]
        assert held["until"] is None
        cells[tuple(held["corps"]), held["from"]] += 1
        for date in (50, 54, 55):
            assert plans[f"t0_{date}"] == {**held, "until": date}
    expected = product(((3, 5), (4, 6, 7), (3, 5, 6, 7)), (40, 42, 44))
    assert cells == dict.fromkeys(expected, 48)


@pytest.mark.parametrize("split", ["a", "transfer"])
def test_collect_shares_each_stream_and_checks_every_release_boundary(jobs, monkeypatch, split):
    panel = [j for j in jobs if j["split"] == split]
    clock = grid.clock()
    quiet = grid.load(grid.ARCHIVE)["transfer"][0]["branches"]["quiet"]

    def run(requests, workers, game):
        assert workers == 2 and game == grid.GAME
        assert requests == [
            (j["seed"], j["futureSeed"], exposure.plans(split, i), clock) for i, j in enumerate(panel)
        ]
        return [
            dict(j, branches={k: quiet.copy() for k in plans})
            for j, (_, _, plans, _) in zip(panel, requests, strict=True)
        ]

    monkeypatch.setattr(grid, "run_jobs", run)
    rows = exposure.collect(jobs, split, 2)
    branches = rows[0]["branches"]
    for name, plan in exposure.plans(split, 0).items():
        end = plan["until"]
        if end is None:
            continue
        # Reports precede orders. A withdrawal at 55 may first affect report 56.
        history = branches[name]["history"] = [frame.copy() for frame in quiet["history"]]
        history[end][0] += 1
        exposure.validate(rows, jobs, split)
        history[end - 1][0] += 1
        with pytest.raises(ValueError, match="before release"):
            exposure.validate(rows, jobs, split)
        history[end - 1] = quiet["history"][end - 1]
    branches.pop(next(k for k in branches if "_" in k))
    with pytest.raises(ValueError, match="Unpaired"):
        exposure.validate(rows, jobs, split)
