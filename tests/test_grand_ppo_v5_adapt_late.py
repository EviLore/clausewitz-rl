"""Independent replication of the late report comparison."""

import numpy as np

from research.grand_ppo import v5_adapt_grid as grid
from research.grand_ppo import v5_adapt_late as late
from research.grand_ppo import v5_adapt_late_report as study
from research.grand_ppo.v5_adapt import inputs
from research.grand_ppo.v5_adapt_fit import predict_cutoff


def test_early_predictions_use_no_late_frames():
    data = grid.load(late.ARCHIVE)
    x = inputs(data["transfer"][:2])
    replacement = x.copy()
    replacement[:, 47:] += 10_000
    for model in data["frozen"]["cutoff"].values():
        assert model["parameters"] == 4257
        early = predict_cutoff(model, x)
        np.testing.assert_array_equal(early, predict_cutoff(model, replacement))
        pairs = early.reshape(-1, len(grid.NAMES))
        np.testing.assert_array_equal(pairs[:, 1::2], pairs[:, 2::2])


def test_fresh_replication_is_disjoint_and_bound_applies_to_cutoff():
    original = grid.load(grid.ARCHIVE)
    data = grid.load(late.ARCHIVE)
    prior = original["frozen"]["design"]["jobs"]
    fresh = data["frozen"]["design"]["jobs"]
    old = {j[k] for j in prior for k in ("seed", "futureSeed")}
    assert old.isdisjoint(j[k] for j in fresh for k in ("seed", "futureSeed"))
    last = fresh[-1]
    final_opening = grid.SPLITS["transfer"][0] - 1
    request = (last["seed"], last["futureSeed"], grid.plans("transfer", final_opening), grid.clock())
    assert grid.run_jobs([request], 1, grid.GAME) == data["transfer"][-1:]
    result = study.report(data, original)
    assert result["cost"]["transfer"]["terminal_games"] == 2646
    assert result["history_beats_cutoff"] is True
    assert result["history_beats_bound"] is False
    assert result["adaptive"] is True and result["memory"] is True
    for fit in result["fits"].values():
        pairs = fit["reversals"]
        assert pairs["pairs"] == 378
        assert pairs["strict_reversals"] == 62
        assert pairs["decisions"]["history"]["both_correct_on_reversals"] == 32
        np.testing.assert_allclose(pairs["shared_ceiling"], 672.5 / 756)
        assert pairs["decisions"]["cutoff"]["switches_all_pairs"] == 0
        assert pairs["decisions"]["cutoff"]["vs_shared_ceiling"]["ci95"][1] <= 0
        assert fit["transfer"]["attackers"]["scores"]["cutoff"] <= pairs["shared_ceiling"]
