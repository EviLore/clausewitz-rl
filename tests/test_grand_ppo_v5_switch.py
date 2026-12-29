"""Check disjoint panels, remote replay and the two-fit decision rules."""

import json
from collections import Counter
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from research.grand_ppo import v5_exposure_grid as exposure
from research.grand_ppo import v5_switch_grid as grid
from research.grand_ppo import v5_switch_kaggle as kaggle
from research.grand_ppo import v5_switch_report as report
from research.grand_ppo import v5_switch_stress as stress
from research.grand_ppo.v5_joint_grid import load


def test_panels_are_balanced_and_streams_are_disjoint():
    jobs = grid.streams() + stress.jobs()
    assert Counter(j["split"] for j in jobs) == {
        "a": 288,
        "b": 288,
        "transfer": 432,
        "stress": 108,
    }
    streams = {j[k] for j in jobs for k in ("seed", "futureSeed")}
    assert len(streams) == 2 * len(jobs)
    prior = load(exposure.ARCHIVE)["frozen"]["design"]["jobs"]
    assert streams.isdisjoint(j[k] for j in prior for k in ("seed", "futureSeed"))
    training = ((3, 4), (4, 5, 6), (3, 4, 5, 6, 7))
    for split, rosters, starts, n in [
        ("a", training, (41, 43), 48),
        ("b", training, (41, 43), 48),
        ("transfer", exposure.ROSTERS, (40, 42, 44), 48),
        ("stress", exposure.ROSTERS, (39, 45), 18),
    ]:
        cells = Counter()
        module = stress if split == "stress" else grid
        for i in range(module.SPLITS[split][0]):
            plans = module.plans(split, i)
            held = plans["s0"]
            cells[tuple(held["corps"]), held["from"]] += 1
            assert held["until"] is None
            assert plans["quiet"]["from"] is None
            assert ("t0_50" in plans) == (split not in grid.FITS)
            for d in (54, 55):
                assert plans[f"t0_{d}"] == {**held, "until": d}
        assert cells == dict.fromkeys(product(rosters, starts), n)


def test_private_cpu_package_is_self_contained_and_reproducible(tmp_path, monkeypatch):
    data = kaggle.payload()
    assert set(data) == {"clock", "design_sha256", "files", "jobs"}
    assert len(data["files"]) == 15
    assert all(k.endswith((".cjs", ".js")) for k in data["files"])
    assert len(data["jobs"]) == 108
    monkeypatch.setattr(kaggle, "payload", lambda: data)
    folder = tmp_path / "kernel"
    kaggle.prepare(folder, "user", "test")
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_gpu"] and not meta["enable_tpu"]
    assert meta["id"] == "user/clausewitz-rl-switch-cpu-test"
    compile((folder / "run.py").read_text(), "run.py", "exec")
    with pytest.raises(FileExistsError):
        kaggle.prepare(folder, "user", "test")
    with pytest.raises(ValueError, match="outside"):
        kaggle.worker.simulate({"files": {"../bad.js": ""}}, tmp_path, "node")


def test_flips_distinguish_neutral_changes_from_keeping():
    original = np.zeros((4, 5), dtype=bool)
    action = original.copy()
    action[:3, 1] = True
    before = np.full((4, 5), 0.5)
    actual = before.copy()
    actual[:2, 1] = [1.0, 0.0]
    changes = report.flips(actual, before, action, original)
    assert changes["s0"] == {"beneficial": 1, "costly": 1, "neutral": 1}
    assert not any(changes["quiet"].values())


@pytest.mark.parametrize(
    "term,cutoff",
    [
        ("late_pairs", 0),
        ("response", 0),
        ("t50", -0.02),
        ("sustained", -0.02),
        ("absolute", 0),
    ],
)
def test_verdict_requires_every_lower_endpoint_in_both_fits(term, cutoff):
    positive = {"ci95": [0.01, 0.05]}
    key = "enriched_vs_base"
    fits = {
        k: {
            key: {
                p: deepcopy(positive)
                for p in ("late_pairs", "response", "t50", "sustained")
            },
            "policies": {"enriched": {"response": deepcopy(positive)}},
        }
        for k in grid.FITS
    }
    assert report.verdict(fits, key)["passed"]
    b = fits["b"]
    interval = (
        b["policies"]["enriched"]["response"] if term == "absolute" else b[key][term]
    )
    interval["ci95"][0] = cutoff
    assert not report.verdict(fits, key)["passed"]


def test_timings_and_training_integrity_are_checked():
    timing = load(stress.ARCHIVE)
    timing["rows"][0]["seed"] += 1
    with pytest.raises(ValueError, match="Timing panel"):
        stress.verify(timing)
    data = load(grid.ARCHIVE)
    data["training"]["b"][0]["branches"]["s0"]["farm"]["orders"] += 1
    with pytest.raises(ValueError, match="Wrong training"):
        report.verify(data)


def test_archive_accounting_and_gain_decomposition():
    data = load(grid.ARCHIVE)
    result = report.report(data, load(stress.ARCHIVE))
    for training in result["training"].values():
        assert training["cost"]["terminal_games"] == 288 * 4 * 3
        assert training["pool_sizes"]["all"] == 576
        assert training["pool_sizes"]["reversal"] <= sum(
            a["reversals"] for a in training["audit"].values()
        )
    for key, n in [("transfer", 432), ("stress", 108)]:
        p = result[key]
        assert p["cost"]["terminal_games"] == n * 5 * 3
        for fit in p["fits"].values():
            for contrast in (
                "ordinary_vs_base",
                "enriched_vs_base",
                "enriched_vs_ordinary",
            ):
                diff = fit[contrast]
                assert diff["late_pairs"]["mean"] == pytest.approx(
                    diff["held_choice"]["mean"] + diff["response"]["mean"]
                )
            for policy in fit["policies"].values():
                for date, counts in policy["reversals"].items():
                    assert (
                        counts["both_correct"]
                        + counts["both_wrong"]
                        + counts["unchanged"]
                        == p["audit"][date]["reversals"]
                    )


def test_observable_bound_groups_across_openings_and_respects_the_head():
    base = np.zeros((2, 5), dtype=bool)
    delta = np.zeros((10, 20))
    farm = np.array([[1, 1, 1, 1, 1], [1, 0, 1, 0, 0]])
    ridge = 1 - farm
    assert report.observable_bound(delta, base, ridge, farm) == {
        "distinct_inputs": 1,
        "conflicting_inputs": 1,
        "late_score_bound": 0.5,
    }
    base[0, 1] = True
    assert report.observable_bound(delta, base, ridge, farm)["late_score_bound"] == 0.75
    delta[[3, 4], 0] = 1
    assert report.observable_bound(delta, base, ridge, farm)["late_score_bound"] == 1


def test_response_sources_separate_reversals_from_sustained_ties_and_errors():
    gap = np.array([[0, 1, 0, -1, 1], [0, 0, 0, 1, 0]])
    action = np.array([[0, 1, 0, 0, 0], [0, 0, 0, 1, 1]], dtype=bool)
    out = report.response_sources(action, gap)
    assert out["strict_reversal"].tolist() == [0.25, 0]
    assert out["same_preference"].tolist() == [-0.25, 0]
    assert out["sustained_tie"].tolist() == [0, 0.25]
    expected = report.response_components(action, np.zeros_like(gap), gap)
    np.testing.assert_array_equal(sum(out.values()), expected["response"])
