"""Check paired training, report access and replay for the timing experiment."""

import json

import numpy as np
import pytest
import torch

from research.grand_ppo import v5_adapt_fit as base
from research.grand_ppo import v5_exposure_fit as fit


def panel():
    rng = np.random.default_rng(81)
    x = rng.normal(size=(35, 56, 10))
    x[:, :, 0] += np.arange(56)
    x[:, :, 2] = 7
    return x, rng.choice([-1, -0.5, 0, 0.5, 1], len(x))


@pytest.fixture(scope="module")
def models():
    return fit.fit_models(*panel(), 31, updates=3)


def test_contrast_penalizes_differences_within_pairs_only():
    targets = torch.linspace(-1, 1, 14, dtype=torch.float64)
    errors = torch.tensor([9, 1, 1, 2, -1, -1, 1, -4, 0, 2, 3, 3, 1, -3], dtype=torch.float64)
    pred = (targets + errors).requires_grad_()
    mse = fit._loss(pred, targets, "standard")
    assert mse.item() == pytest.approx(errors.square().mean().item())
    extra = fit._loss(pred, targets, "contrast") - mse
    assert extra.item() == pytest.approx(0.5 * (0 + 9 + 4 + 4 + 0 + 16) / 6)
    extra.backward()
    grad = pred.grad.reshape(2, 7)
    torch.testing.assert_close(grad[:, 0], torch.zeros_like(grad[:, 0]))
    torch.testing.assert_close(grad[:, 1::2], -grad[:, 2::2])


def test_matched_complete_opening_batches_across_curricula(monkeypatch):
    x, y = panel()
    calls = []

    def capture(kind, features, targets, objective, batches, metadata):
        calls.append((metadata["seed"], batches.numpy().copy(), targets.numpy().copy()))
        return {}

    monkeypatch.setattr(fit, "_fit", capture)
    fit.fit_models(x, y, 23)
    fit.fit_models(x + 5, -y, 23)
    assert len(calls) == 12
    sampled = np.random.default_rng(23).integers(5, size=(240, 9))
    expected = (sampled[:, :, None] * 7 + np.arange(7)).reshape(240, 63)
    for i, (seed, indices, targets) in enumerate(calls):
        assert seed == 23
        np.testing.assert_array_equal(indices, expected)
        np.testing.assert_array_equal(targets, y if i < 6 else -y)


def test_standard_matches_original_training_with_grouped_indices(models):
    x, y = panel()
    with base._cpu():
        for arch, length in [("history", 56), ("window", 4), ("current", 1)]:
            kind = "current" if arch == "current" else "history"
            reference = base._fit_net(
                x[:, -length:], torch.tensor(y, dtype=torch.float32), kind, 31, fit._batches(5, 31, 3)
            )
            assert models["standard"][arch] == reference
            contrast = models["contrast"][arch]
            assert reference["parameters"] == contrast["parameters"] == 4257
            assert reference["weights"] != contrast["weights"]
            for stat in ("center", "scale"):
                assert reference[stat] == contrast[stat]


def test_only_available_reports_reach_training_and_inference(models):
    x, y = panel()
    before = fit.predict(models, x)
    changed = x.copy()
    changed[:, :52] += 100
    retrained = fit.fit_models(changed, y, 31, updates=3)
    after = fit.predict(models, changed)
    changed[:, 52:55] -= 100
    current_only = fit.predict(models, changed)
    for key in fit.LOSSES:
        assert retrained[key]["history"]["center"] != models[key]["history"]["center"]
        for arch in ("window", "current"):
            assert retrained[key][arch] == models[key][arch]
            np.testing.assert_array_equal(before[key][arch], after[key][arch])
        np.testing.assert_array_equal(before[key]["current"], current_only[key]["current"])
        assert not np.allclose(before[key]["window"], current_only[key]["window"])


def test_deterministic_json_round_trip_and_ungrouped_inference(models):
    x, y = panel()
    state = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    assert fit.fit_models(x, y, 31, updates=3) == models
    before = fit.predict(models, x)
    after = fit.predict(json.loads(json.dumps(models, allow_nan=False)), x[[3, 24, 1]])
    assert set(after) == {"standard", "contrast"}
    for key in fit.LOSSES:
        assert set(after[key]) == {"current", "window", "history"}
        for arch in fit.ARCHES:
            np.testing.assert_allclose(after[key][arch], before[key][arch][[3, 24, 1]], atol=1e-6)
    assert torch.equal(state, torch.random.get_rng_state())
    assert threads == torch.get_num_threads()


def test_reject_partial_openings_and_invalid_training_arguments():
    x, y = panel()
    with pytest.raises(ValueError, match="seven"):
        fit.fit_models(x[:-1], y[:-1], 11)
    with pytest.raises(ValueError, match="finite payoff"):
        fit.fit_models(x, y[:-1], 11)
    with pytest.raises(ValueError, match="seed"):
        fit.fit_models(x, y, True)
    with pytest.raises(ValueError, match="update"):
        fit.fit_models(x, y, 11, updates=0)
