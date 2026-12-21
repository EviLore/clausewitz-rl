"""Unit tests for Grand ExIt v7 evaluation helpers (non-stationary eval & seed-clustered paired CI)."""

from __future__ import annotations

import shutil

import pytest

from research.grand_ppo import v3_train, v7_eval
from research.grand_ppo.plans import GrandRecurrentPlanPolicy

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


@node
def test_evaluate_vs_nonstationary_and_paired_ci(monkeypatch):
    monkeypatch.setattr(v3_train, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))
    monkeypatch.setattr(v7_eval, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))
    pol = GrandRecurrentPlanPolicy(width=8, belief_hidden=16).eval()

    ev_intact = v7_eval.evaluate_vs_nonstationary(
        pol,
        "waypoint-turn",
        [82009, 82010],
        styles=("feint_west_pivot_east", "quiet_probe_then_flank"),
        pivot_turn=29,
        deterministic=True,
        belief_mode="intact",
    )
    ev_cur = v7_eval.evaluate_vs_nonstationary(
        pol,
        "waypoint-turn",
        [82009, 82010],
        styles=("feint_west_pivot_east", "quiet_probe_then_flank"),
        pivot_turn=29,
        deterministic=True,
        belief_mode="current_only",
    )
    assert ev_intact["games"] == 8
    assert set(ev_intact["by_style"].keys()) == {"feint_west_pivot_east", "quiet_probe_then_flank"}
    ci = v7_eval._paired_ci_ns(ev_intact["per_game"], ev_cur["per_game"], [82009, 82010])
    assert ci["n_games"] == 8
    assert len(ci["ci95_seed_clustered"]) == 2
