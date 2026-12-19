"""End-to-end checks for the paired grid, search archive and clock control."""

import copy
import subprocess

import numpy as np
import pytest

from research.grand_ppo import v5_clock as clock
from research.grand_ppo import v5_joint_grid as grid
from research.grand_ppo.v5_clock_report import report
from research.grand_ppo.v5_joint import confirm
from research.grand_ppo.v5_joint_report import effect, metrics
from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
)


def test_outcome_precedence_and_paired_control():
    for own, opp, winner in [(False, False, -1), (True, False, 0), (False, True, 1), (True, True, 1)]:
        g = {"own": 2, "opp": 4, "standing": own, "oppStanding": opp, "winner": winner}
        grid.validate_result(g)
        with pytest.raises(ValueError, match="Winner"):
            grid.validate_result({**g, "winner": (winner + 1) % 2})
    controls = grid.load(grid.ARCHIVE)["data"]["controls"]
    controls[1]["laterOrders"] += 1
    with pytest.raises(ValueError):
        grid.validate_controls(controls)


def test_two_way_resampling_does_not_split_paired_observations():
    # Every paired game shifts by the same amount, regardless of its initial value.
    a = np.arange(192, dtype=float).reshape(6, 32)
    assert effect(a + 0.25 - a) == {"mean": 0.25, "ci95": [0.25, 0.25]}
    for x in (np.array([[0, 1]]), np.array([[0], [1]])):
        assert effect(x) == {"mean": 0.5, "ci95": [0, 1]}


def test_archived_budget_and_replay():
    data = grid.load(grid.ARCHIVE)
    r = metrics(data)
    assert [r["cost"][k]["games"] for k in ("control", "plan", "transfer")] == [32, 864, 2304]
    assert r["cost"]["logical_games_per_method_rule"] == 1728 * 7 * 4
    for arm in r["evaluation"].values():
        assert arm["ranked"]["differences"]["joint_minus_coordinate"]["ci95"][1] < 0
        assert arm["points_only"]["differences"]["joint_minus_coordinate"]["ci95"][0] > 0
    # Training-only replay must ignore evaluation outcomes and reject substituted choices.
    data["transfer"][0]["handoff"] = "1" * 64
    assert confirm(data["data"], data["choices"]) == data["choices_sha256"]
    with pytest.raises(ValueError, match="turn-4"):
        grid.validate_games(data["transfer"], grid.grid_jobs(True))
    data["choices"]["traces"]["ranked"]["coordinate"][0][0][-1] = 99
    with pytest.raises(ValueError, match="training-only"):
        confirm(data["data"], data["choices"])


def test_clock_only_archive_and_unavailable_orders():
    assert_disjoint_panels(
        planning=grid.PLANNING,
        transfer=grid.TRANSFER,
        clock=clock.PANEL,
        dev=DEV_EVAL_SEEDS,
        locked=LOCKED_TEST_SEEDS,
    )
    data = grid.load(clock.ARCHIVE)
    r = report(data)
    assert r["evaluation_games"] == 192
    for sd in clock.FITS:
        policy = r["policies"][f"onehot_{sd}"]
        for opp in grid.OPPONENTS:
            assert policy[opp]["matching_endings"] == 32
            assert r["policies"][f"constant_{sd}"][opp]["issued"] == 0
    damaged = copy.deepcopy(data)
    damaged["training"]["model"]["fits"]["onehot_42"]["choices"].reverse()
    with pytest.raises(ValueError, match="hash"):
        report(damaged)
    data["games"][data["aliases"]["onehot_42"]][0]["skipped"] += 1
    with pytest.raises(ValueError, match="scheduled order"):
        report(data)


def test_real_adapters_replay_both_public_and_compact_views():
    data = grid.load(grid.ARCHIVE)
    teacher = grid.REFERENCE
    seed = grid.PLANNING[0]
    job = (seed, "staff", *teacher)
    live = grid.simulate([job], 1)[0]
    stored = next(
        g for g in data["data"]["planning"] if (g["seed"], g["farm"], g["defense"]) == (seed, *teacher)
    )
    assert live == stored
    demo = grid.run_jobs([(seed, "staff", {"teacher": teacher})], 1, clock.ADAPTER)[0]
    assert all(live[k] == demo[k] for k in clock.TERMINAL)
    assert live["openingOrders"] + live["laterOrders"] == demo["issued"]
    assert all(len(bundle) <= 4 for bundle in demo["actions"])
    # Reuse ordinary public commands with no access to the teacher at execution time.
    replay = grid.run_jobs([(seed, "staff", {"schedule": demo["actions"]})], 1, clock.ADAPTER)[0]
    assert replay == {k: v for k, v in demo.items() if k != "actions"}


def test_js_adapters_reject_malformed_schedules():
    code = """
    const a=require("node:assert/strict");
    const {play}=require(process.argv[1]);
    const {orders}=require(process.argv[2]);
    a.throws(()=>orders({},6,0),/farm/);
    a.throws(()=>orders({},0,-1),/defense/);
    const plan=Array.from({length:108},()=>[]);
    const invoke=()=>play(114921,"staff",{schedule:plan});
    plan[0]=[{c:0,mode:"hold"},{c:0,mode:"press",target:13}];
    a.throws(invoke,/Duplicate/);
    plan[0]=Array.from({length:5},(_,c)=>({c,mode:"hold"}));
    a.throws(invoke,/four/);
    plan[0]=[{c:1,mode:"hold",at:12}];
    a.throws(invoke,/fields/);
    """
    subprocess.run(["node", "-e", code, str(clock.ADAPTER), str(grid.GAME)], check=True)
