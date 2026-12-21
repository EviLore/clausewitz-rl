"""Test the paired late contrast, the frozen inputs and an independent replay."""

from copy import deepcopy

import numpy as np
import pytest

from research.grand_ppo import v5_exposure as study
from research.grand_ppo import v5_exposure_grid as grid
from research.grand_ppo import v5_exposure_report as report
from research.grand_ppo.v5_adapt import digest
from research.grand_ppo.v5_adapt_grid import GAME, clock
from research.grand_ppo.v5_exposure_fit import predict
from research.grand_ppo.v5_joint_grid import load, points, run_jobs


@pytest.fixture(scope="module")
def data():
    return load(grid.ARCHIVE)


def test_late_scores_use_one_sustained_twin_per_withdrawal():
    values = np.eye(5)
    np.testing.assert_array_equal(report.panels(values)["late_pairs"], [0, 0.5, 0, 0.25, 0.25])
    # The best shared assignment for the first pair is ridge (2 points).
    # The second pair splits (1 point either way), so the bound is 3/4.
    ridge = np.array([[0, 1, 0, 1, 0]])
    farm = 1 - ridge
    assert report.shared_bound(ridge, farm).item() == 0.75
    assert report.shared_bound(farm, ridge).item() == 0.75
    bounds = report.pair_bounds(ridge, farm)
    assert bounds["54"].item() == 1.0 and bounds["55"].item() == 0.5


def test_switch_value_uses_only_the_sustained_action_as_reference():
    # On both openings farm wins if pressure persists, ridge wins if it ends.
    # The first policy changes both decisions correctly, the second does the reverse.
    farm = np.array([[0, 1, 0, 0, 0]] * 2)
    actions = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 1]], dtype=bool)
    terms = report.response_components(actions, 1 - farm, farm)
    np.testing.assert_array_equal(terms["held_choice"], [0.5, 0.5])
    np.testing.assert_array_equal(terms["response"], [0.5, -0.5])


def test_decision_audit_separates_missed_and_backwards_switches():
    # Strict reversals in the first three rows. Last case ties on the held attack.
    gaps = np.array([[0, 1, 0, 0, -1], [0, -1, 0, 0, 1], [0, 1, 0, 0, -1], [0, 0, 0, 0, 1]])
    actions = np.array([[0, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 1, 0, 0, 1], [0, 0, 0, 0, 1]], dtype=bool)
    assert report.paired_decisions(actions, gaps)["55"] == {
        "switches": 3,
        "unchanged": 1,
        "both_correct": 1,
        "both_wrong": 1,
    }


def test_gain_and_retention_are_strict_separate_two_fit_criteria():
    row = {k: {"ci95": [0.01, 0.05]} for k in ("late_pairs", "sustained", "t50")}
    fit = {"exposure": {"standard_history": row}}
    fits = {"a": fit, "b": deepcopy(fit)}
    assert report.verdict(fits)["gain_with_retention"]
    row["t50"]["ci95"][0] = -0.02
    assert report.verdict(fits) == {"late_gain": True, "retention": False, "gain_with_retention": False}
    row["late_pairs"]["ci95"][0] = 0
    assert not report.verdict(fits)["late_gain"]


def test_archive_rejects_changes_to_models_training_and_transfer(data, monkeypatch):
    frozen = data["frozen"]
    assert digest(frozen) == "b24d60dffdcca20f7ef44ca4bb6d6bfb219c4eba8ec98ad52acb336ed079f9b5"
    monkeypatch.setattr(grid, "streams", lambda: frozen["design"]["jobs"])
    changed = deepcopy(frozen)
    changed["fits"]["a"]["models"]["mixed"]["standard"]["history"]["center"][0] += 1
    with pytest.raises(ValueError, match="selectors"):
        study.verify({**data, "frozen": changed})
    with pytest.raises(ValueError, match="Transfer records"):
        study.verify({**data, "transfer": data["transfer"][::-1]})
    training = {**data["training"], "a": list(data["training"]["a"])}
    training["a"][0] = deepcopy(training["a"][0])
    training["a"][0]["branches"]["quiet"]["history"][-1][1] += 1
    with pytest.raises(ValueError, match="Wrong training"):
        study.verify({**data, "training": training})


def test_replay_both_training_replacement_patterns_and_new_opponents(data):
    samples = [("a", 0), ("b", 95), ("transfer", 16), ("transfer", 431)]
    panels = {**data["training"], "transfer": data["transfer"]}
    sequence = clock()
    rows = [panels[k][i] for k, i in samples]
    requests = [
        (r["seed"], r["futureSeed"], grid.plans(k, i), sequence)
        for r, (k, i) in zip(rows, samples, strict=True)
    ]
    assert run_jobs(requests, 2, GAME) == rows


def test_archive_matches_independent_pair_enumeration(data):
    result = report.report(data)
    assert result["late_gain"] and not result["retention"] and not result["gain_with_retention"]
    assert result["audit"]["55"]["reversals"] == 22
    assert result["audit"]["55"]["reversals_same_history"] == 4
    assert sum(c["terminal_games"] for c in result["cost"].values()) == 11376
    rows = data["transfer"]
    order = ("s0", "t0_54", "s0", "t0_55")
    games = [r["branches"][name] for r in rows for name in order]
    x = np.array([g["history"] for g in games])
    for key, fit in result["fits"].items():
        scores = {}
        for curriculum in grid.CURRICULA:
            models = data["frozen"]["fits"][key]["models"][curriculum]
            decisions = predict(models, x)["standard"]["history"] > 0
            earned = [
                points(g["farm" if decision else "ridge"])
                for g, decision in zip(games, decisions, strict=True)
            ]
            scores[curriculum] = np.mean(np.reshape(earned, (432, 4)), axis=1)
            policy = fit["policies"][curriculum + "_standard_history"]
            assert policy["scores"]["late_pairs"] == pytest.approx(scores[curriculum].mean())
            for date, v in policy["decisions"].items():
                assert (
                    v["unchanged"] + v["both_correct"] + v["both_wrong"]
                    == result["audit"][date]["reversals"]
                )
        delta = scores["mixed"] - scores["standard"]
        paired = fit["exposure"]["standard_history"]["late_pairs"]
        assert paired["mean"] == pytest.approx(delta.mean())
        terms = fit["history_decomposition"]
        assert sum(v["difference"]["mean"] for v in terms.values()) == pytest.approx(delta.mean())
        indices = np.random.default_rng(122056).integers(432, size=(5000, 432))
        assert paired["ci95"] == pytest.approx(np.percentile(delta[indices].mean(axis=1), [2.5, 97.5]))
