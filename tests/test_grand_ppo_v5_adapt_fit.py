"""Matched training and information access for the public-report estimators."""

import json

import numpy as np
import pytest
import torch

from research.grand_ppo import v5_adapt_fit as fit


def panel():
    rng = np.random.default_rng(144)
    groups = np.repeat(np.arange(13), 3)
    x = rng.standard_normal((len(groups), 56, 10))
    x[:, :, 1] += np.arange(56)
    x[:, :, 2] = 3.0
    y = np.sign(x[:, -1, 0] + x[:, 46, 0])
    return x, y, groups


@pytest.fixture(scope="module")
def fitted():
    x, y, groups = panel()
    return fit.fit_models(x, y, groups, 31, updates=3)


def test_matched_models_survive_json_round_trip_without_retraining(fitted):
    x, y, groups = panel()
    before = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    assert fitted == fit.fit_models(x, y, groups, 31, updates=3)
    original = fit.predict(fitted, x)
    replay = fit.predict(json.loads(json.dumps(fitted, allow_nan=False)), x)
    assert fitted["metadata"]["examples"] == len(y)
    assert set(original) == {*fit.NETS, "quadratic"}
    for k, values in original.items():
        assert values.shape == y.shape and np.isfinite(values).all()
        np.testing.assert_array_equal(values, replay[k])
        if k in fit.NETS:
            assert fitted[k]["parameters"] == 4257
    assert torch.equal(before, torch.random.get_rng_state())
    assert threads == torch.get_num_threads()


def test_only_accessible_frames_affect_training_and_predictions(fitted):
    x, y, groups = panel()
    scores = fit.predict(fitted, x)
    changed = x.copy()
    changed[:, 45, :] += 1e4
    changed[:, 54, :] += 1e4
    rescored = fit.predict(fitted, changed)
    refit = fit.fit_models(changed, y, groups, 31, updates=3)
    for name in ("two", "repeat", "current", "quadratic"):
        assert fitted[name] == refit[name]
        np.testing.assert_array_equal(scores[name], rescored[name])
    assert fitted["history"]["center"] != refit["history"]["center"]
    changed[:, 46, :] -= 1e4
    rescored = fit.predict(fitted, changed)
    for name in ("current", "repeat", "quadratic"):
        np.testing.assert_array_equal(scores[name], rescored[name])
    assert not np.allclose(scores["two"], rescored["two"])
    np.testing.assert_allclose(fitted["history"]["center"], x.mean(axis=(0, 1)))
    np.testing.assert_allclose(fitted["two"]["center"], x[:, [46, 55]].mean(axis=(0, 1)))
    np.testing.assert_allclose(fitted["current"]["center"], x[:, -1].mean(axis=0))
    assert fitted["current"]["scale"] == fitted["repeat"]["scale"]
    assert fitted["current"]["scale"][2] == 0


def test_all_neural_estimators_receive_the_same_batches(monkeypatch):
    x, y, groups = panel()
    seen = {}

    def capture(x, targets, kind, seed, batches):
        seen[kind] = (seed, batches.tolist())

    monkeypatch.setattr(fit, "_fit_net", capture)
    fit.fit_models(x, y, groups, 12)
    assert len(seen) == 4
    assert all(row == seen["history"] for row in seen.values())
    seed, batches = seen["history"]
    assert seed == 12 and np.shape(batches) == (240, 64)
    assert 0 <= np.min(batches) <= np.max(batches) < len(y)


def test_grouped_quadratic_cv_recomputes_each_training_fold(fitted):
    x, y, groups = panel()
    q = fitted["quadratic"]
    assert len(q["weights"]) == 65
    folds = q["validation_groups"]
    assert len(folds) == 5
    assert sorted(k for fold in folds for k in fold) == sorted(set(groups))
    # Independent ridge reference via augmented least squares, unpenalized bias.
    rows = x[:, -1]
    terms = np.column_stack([rows] + [rows[:, i] * rows[:, j] for i in range(10) for j in range(i, 10)])
    losses = np.zeros(len(q["penalties"]))
    for fold in folds:
        test = np.isin(groups, fold)
        train = terms[~test]
        scale = train.std(axis=0)
        valid = scale > 1e-12
        z = (terms[:, valid] - train[:, valid].mean(axis=0)) / scale[valid]
        a = np.column_stack((np.ones(len(x)), z))
        penalty = np.eye(a.shape[1])
        penalty[0, 0] = 0.0
        b = np.r_[y[~test], np.zeros(len(penalty))]
        for i, lam in enumerate(q["penalties"]):
            augmented = np.vstack((a[~test], penalty * np.sqrt(len(train) * lam)))
            slope = np.linalg.lstsq(augmented, b, rcond=None)[0]
            losses[i] += np.square(a[test] @ slope - y[test]).sum()
    np.testing.assert_allclose(q["cv_mse"], losses / len(x), atol=1e-10)
    assert q["penalty"] == q["penalties"][losses.argmin()]


def test_constant_targets_and_invalid_inputs():
    x, y, groups = panel()
    constant = fit._fit_quadratic(x, np.ones(len(x)), groups, np.random.default_rng(4))
    assert constant["penalty"] == 10.0
    assert constant["intercept"] == 1.0 and not any(constant["weights"])
    with pytest.raises(ValueError, match="distinct openings"):
        fit.fit_models(x, y, groups % 4, 0)
    with pytest.raises(ValueError, match="finite"):
        fit.fit_models(x[:, :-1], y, groups, 0)
    with pytest.raises(ValueError, match="payoff"):
        fit.fit_models(x, y[:-1], groups, 0)
    with pytest.raises(ValueError, match="integer opening"):
        fit.fit_models(x, y, groups.astype(float), 0)
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit.fit_models(x, y, groups, 0)


def test_cutoff_matches_history_batches_but_loses_all_reports_after_turn_47(monkeypatch):
    x, y, groups = panel()
    captured = []

    def capture(reports, targets, kind, seed, batches):
        if kind == "history":
            captured.append((reports.copy(), targets.tolist(), seed, batches.tolist()))

    monkeypatch.setattr(fit, "_fit_net", capture)
    fit.fit_models(x, y, groups, 42)
    fit.fit_cutoff(x, y, 42)
    full, early = captured
    assert early[1:] == full[1:]
    np.testing.assert_array_equal(early[0], full[0][:, :47])
