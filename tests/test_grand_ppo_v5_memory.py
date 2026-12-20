"""Decision thresholds, withdrawal visibility, and replay of the frozen memory experiment."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from research.grand_ppo import v5_memory as study
from research.grand_ppo import v5_memory_grid as grid
from research.grand_ppo import v5_memory_report as report
from research.grand_ppo.v5_adapt import digest, inputs
from research.grand_ppo.v5_adapt_grid import GAME, NAMES, clock
from research.grand_ppo.v5_joint_grid import load, points, run_jobs
from research.grand_ppo.v5_memory_fit import predict


@pytest.fixture(scope="module")
def data():
    return load(grid.ARCHIVE)


def test_exact_bootstrap_counts_all_ordered_opening_samples():
    values = np.array([[1, -0.5], [0, 0], [-1, 0], [0.5, 0.5], [0, 0]])
    samples = [values[list(idx)].mean() for idx in product(range(5), repeat=5)]
    exact = report.exact_interval(values)
    limits = np.quantile(samples, [0.025, 0.975], method="inverted_cdf")
    assert exact["ci95"] == pytest.approx(limits)
    assert exact["fraction_at_or_below_margin"] == pytest.approx(np.mean(np.array(samples) <= -0.02))
    assert report.exact_interval(np.zeros((216, 6)))["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="half-point"):
        report.exact_interval(np.array([[0, -0.25]]))


def test_strict_margin_and_two_fit_requirement():
    comparisons = {
        "window_vs_history": {"ci95": [-0.019, 0.01]},
        **{"history_vs_" + name: {"ci95": [0.01, 0.03]} for name in report.CONTROLS},
    }
    reference = {
        "transfer": {"attackers": {"contrasts": comparisons}},
        "reversals": {"decisions": {"history": {"vs_shared_ceiling": {"ci95": [0.01, 0.04]}}}},
    }
    fits = {"a": reference, "b": deepcopy(reference)}
    result = report.verdict(fits)
    assert result["window_noninferior"] and not result["window_loss_over_margin"]
    assert result["history_beats_controls"] and result["history_beats_bound"]
    comparisons["window_vs_history"]["ci95"] = [-0.02, 0.001]
    comparisons["history_vs_set"]["ci95"] = [0.0, 0.05]
    assert not report.verdict(fits)["window_noninferior"]
    assert not report.verdict(fits)["history_beats_controls"]
    comparisons["window_vs_history"]["ci95"] = [-0.04, -0.021]
    assert not report.verdict(fits)["window_loss_over_margin"]
    fits["b"] = deepcopy(reference)
    assert report.verdict(fits)["window_loss_over_margin"]


def test_audit_distinguishes_unobservable_and_visible_reversals():
    def branch(history, farm_wins):
        return {
            "history": history,
            "farm": {"winner": int(not farm_wins)},
            "ridge": {"winner": int(farm_wins)},
            "engaged": [3],
            "returned": [],
        }

    branches = {}
    for i in range(3):
        branches[f"s{i}"] = branch([0] * 56, True)
        branches[f"t{i}"] = branch([0] * 56, False)
    branches["t0"]["history"][52] = 1
    branches["t1"]["history"][55] = 1
    branches["t1"]["returned"] = [3]
    stats = report.by_release([{"branches": branches}], [grid.plans("transfer", 0)])
    assert stats["49"]["reversals_same_current"] == 1 and stats["49"]["reversals_same_history"] == 0
    assert stats["54"]["any_returned"] == 1 and stats["54"]["same_current"] == 0
    assert stats["55"]["reversals_same_history"] == 1 and stats["55"]["any_returned"] == 0


def test_frozen_archive_rejects_changed_labels_or_selectors(data, monkeypatch):
    frozen = data["frozen"]
    assert digest(frozen) == "f2745ce8e1494a6dfbe08cf1017c1109a3dea3bc2e8dc561986d247dab96b470"
    monkeypatch.setattr(grid, "streams", lambda: frozen["design"]["jobs"])
    changed = deepcopy(frozen)
    changed["fits"]["a"]["models"]["window"]["length"] = 8
    with pytest.raises(ValueError, match="selectors"):
        study.verify({**data, "frozen": changed})
    with pytest.raises(ValueError, match="Transfer records"):
        study.verify({**data, "transfer": data["transfer"][::-1]})


def test_live_replay_of_training_and_held_out_schedules(data):
    samples = [("a", 0), ("b", 59), ("transfer", 17), ("transfer", 215)]
    panels = {**data["training"], "transfer": data["transfer"]}
    rows = [panels[k][i] for k, i in samples]
    sequence = clock()
    requests = [
        (row["seed"], row["futureSeed"], grid.plans(k, i), sequence)
        for row, (k, i) in zip(rows, samples, strict=True)
    ]
    assert run_jobs(requests, 2, GAME) == rows


def test_transfer_score_matches_independent_enumeration(data):
    r = report.report(data)
    assert sum(x["terminal_games"] for x in r["cost"].values()) == 7056
    assert not r["window_noninferior"] and not r["window_loss_over_margin"]
    assert r["history_beats_controls"] and not r["history_beats_bound"]
    assert r["withdrawals"]["55"]["strict_reversals"] == 15
    assert r["withdrawals"]["55"]["reversals_same_current"] == 0
    rows = data["transfer"]
    assert all(g["pairs"] == 216 for g in r["withdrawals"].values())
    assert (
        sum(g["same_current"] for g in r["withdrawals"].values())
        == r["transfer_visibility"]["same_current"]
    )
    for k, summary in r["fits"].items():
        assert summary["window"]["length"] == 4
        assert summary["by_release"]["history"]["55"]["both_correct_on_reversals"] == 0
        assert (summary["window_vs_history_exact"]["ci95"][0] > -report.MARGIN) == (k == "a")
        w = summary["window"]
        assert w["lengths"][np.argmax(w["cv_gain"])] == w["length"]
        models = data["frozen"]["fits"][k]["models"]
        predictions = predict(models, inputs(rows))
        expected = {}
        for name in ("history", "window", "set", "current", "two"):
            selected = predictions[name].reshape(len(rows), len(NAMES))
            earned = [
                points(row["branches"][arm]["farm" if selected[i, j] > 0 else "ridge"])
                for i, row in enumerate(rows)
                for j, arm in enumerate(NAMES)
                if arm != "quiet"
            ]
            assert len(earned) == 1296
            expected[name] = sum(earned) / len(earned)
            assert summary["transfer"]["attackers"]["scores"][name] == pytest.approx(expected[name])
            dates = summary["by_release"][name].values()
            assert np.mean([v["score"] for v in dates]) == pytest.approx(expected[name])
            assert (
                sum(v["both_correct_on_reversals"] for v in dates)
                == summary["reversals"]["decisions"][name]["both_correct_on_reversals"]
            )
        contrast = summary["transfer"]["attackers"]["contrasts"]["window_vs_history"]
        assert contrast["mean"] == pytest.approx(expected["window"] - expected["history"])
