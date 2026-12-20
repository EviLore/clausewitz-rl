"""Grouped window selection and permutation-invariant public-report learning."""

import json

import numpy as np
import pytest
import torch

from research.grand_ppo import v5_adapt_fit as base
from research.grand_ppo import v5_memory_fit as fit


def panel():
    rng = np.random.default_rng(107)
    groups = rng.permutation(np.repeat(np.arange(8) + 11, 7))
    x = rng.normal(size=(len(groups), 56, 10))
    x[:, :, 0] = groups[:, None]
    x[:, :, 1] += np.arange(56)
    x[:, :, 2] = 7
    y = np.sign(x[:, -3, 3] - x[:, -1, 5])
    return x, y, groups


@pytest.fixture(scope="module")
def models():
    return fit.fit_models(*panel(), seed=31, updates=3)


def test_baselines_and_round_trip(models):
    x, y, groups = panel()
    baseline = base.fit_models(x, y, groups, seed=31, updates=3)
    assert baseline == {k: models[k] for k in baseline}
    state, threads = torch.random.get_rng_state(), torch.get_num_threads()
    assert models == fit.fit_models(x, y, groups, seed=31, updates=3)
    original = fit.predict(models, x)
    replay = fit.predict(json.loads(json.dumps(models, allow_nan=False)), x)
    assert set(original) == {*base.NETS, "quadratic", "window", "set"}
    for key, values in original.items():
        assert values.shape == y.shape and np.isfinite(values).all()
        np.testing.assert_array_equal(values, replay[key])
    for key in ("window", "set"):
        assert (
            models[key]["parameters"] == sum(np.size(w) for w in models[key]["weights"].values()) == 4257
        )
    assert torch.equal(state, torch.random.get_rng_state())
    assert threads == torch.get_num_threads()


def test_permutations_do_not_affect_set_training_or_predictions(models):
    x, y, groups = panel()
    rng = np.random.default_rng(5)
    perm = rng.permuted(np.broadcast_to(np.arange(55), (len(x), 55)), axis=1)
    changed = x.copy()
    changed[:, :-1] = x[np.arange(len(x))[:, None], perm]
    refit = fit.fit_models(changed, y, groups, 31, updates=3)
    assert refit["set"] == models["set"]
    expected = fit.predict(models, x)["set"]
    np.testing.assert_array_equal(expected, fit.predict(models, changed)["set"])
    changed[:, [0, -1]] = changed[:, [-1, 0]]
    assert not np.allclose(expected, fit.predict(models, changed)["set"])
    np.testing.assert_allclose(models["set"]["past"]["center"], x[:, :-1].mean(axis=(0, 1)))
    np.testing.assert_allclose(models["set"]["current"]["center"], x[:, -1].mean(axis=0))
    assert models["set"]["current"]["scale"][2] == models["set"]["past"]["scale"][2] == 0


def test_window_access_and_length_validation(models):
    x, y, groups = panel()
    length = models["window"]["length"]
    np.testing.assert_allclose(models["window"]["center"], x[:, -length:].mean(axis=(0, 1)))
    changed = x.copy()
    changed[:, : -max(fit.LENGTHS)] += 100
    assert models["window"] == fit.fit_models(changed, y, groups, 31, updates=3)["window"]
    changed[:, :-length] -= 1000
    np.testing.assert_array_equal(
        fit.predict(models, x)["window"], fit.predict(models, changed)["window"]
    )
    with pytest.raises(ValueError, match="window length"):
        fit.predict({**models, "window": {**models["window"], "length": 56}}, x)
    with pytest.raises(ValueError, match="finite"):
        fit.predict(models, x[:, :-1])


def test_grouped_cv_scores_and_matched_minibatches(monkeypatch):
    x, y, groups = panel()
    training, validation, sets = [], [], []
    fit_net, fit_set = base._fit_net, fit._fit_set

    def record_training(reports, targets, kind, seed, batches):
        training.append((reports, targets.tolist(), seed, batches.tolist()))
        return fit_net(reports, targets, kind, seed, batches)

    def record_set(reports, targets, metadata, batches):
        sets.append((targets.tolist(), metadata["seed"], batches.tolist()))
        return fit_set(reports, targets, metadata, batches)

    def validation_prediction(kind, model, reports):
        validation.append(reports)
        np.testing.assert_allclose(model["center"], training[-1][0].mean(axis=(0, 1)))
        # Only length eight predicts the sign of the gap. Zero values must select ridge.
        direction = {4: 0, 8: 1, 16: -1}[reports.shape[1]]
        return direction * (reports[:, -3, 3] - reports[:, -1, 5])

    monkeypatch.setattr(base, "_fit_net", record_training)
    monkeypatch.setattr(fit, "_fit_set", record_set)
    monkeypatch.setattr(base, "_predict_net", validation_prediction)
    w = fit.fit_models(x, y, groups, 31, updates=2)["window"]
    assert w["lengths"] == [4, 8, 16] and w["length"] == 8
    assert len(w["validation_groups"]) == 3
    assert sorted(group for ids in w["validation_groups"] for group in ids) == sorted(set(groups))
    assert len(training) == 4 + 9 + 1 and len(validation) == 9
    assert sets[0] == training[0][1:] == training[-1][1:]
    np.testing.assert_array_equal(training[-1][0], x[:, -8:])
    for i, ids in enumerate(w["validation_groups"]):
        valid = np.isin(groups, ids)
        assert w["fold_gain"][i] == [0, float((y[valid] > 0).sum()), -float((y[valid] < 0).sum())]
        for j, length in enumerate(w["lengths"]):
            tr, targets, seed, batches = training[4 + 3 * i + j]
            np.testing.assert_array_equal(tr, x[~valid, -length:])
            np.testing.assert_array_equal(validation[3 * i + j], x[valid, -length:])
            assert targets == y[~valid].tolist()
            assert seed == 31 and batches == training[4 + 3 * i][3]
    np.testing.assert_array_equal(w["cv_gain"], np.sum(w["fold_gain"], axis=0))
    tied = fit.fit_models(x, np.zeros_like(y), groups, 31, updates=1)["window"]
    assert tied["cv_gain"] == [0, 0, 0] and tied["length"] == 4
