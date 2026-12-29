"""The correction can see one base action and twenty recent differences."""

import numpy as np
import pytest
import torch

from research.grand_ppo import v5_switch_fit as switch
from research.grand_ppo import v5_switch_grid as grid


def test_changes_are_signed_and_have_no_level_or_older_frames():
    x = np.arange(2 * 56 * 10).reshape(2, 56, 10)
    x[:, -1, 1] -= 50
    z = switch.changes(x)
    assert z.shape == (2, 20)
    assert z[0, [0, 1, 10, 11]].tolist() == [10, -40, 20, -30]
    x[:, :-3] = -25
    x[:, -3:] += np.arange(10)
    np.testing.assert_array_equal(switch.changes(x), z)


def test_pools_require_distinguishable_reversals_and_visible_strict_negatives():
    z = np.array([[0], [1], [0], [3], [4], [5], [0], [0], [0]])
    a = np.array([0, 0, 0, 1, 1, 1, 0, 1, 1])
    y = np.array([1, -1, -1, -1, -1, 0, 1, -1, 1])
    pools = switch.pair_pools(z, a, y)
    assert pools["reversal"].tolist() == [[0, 1], [6, 7]]
    assert pools["hard"].tolist() == [[3, 4]]
    assert len(pools["all"]) == 6
    batches = switch.batches(pools, 42, 30)
    ordinary, enriched = (batches[k].reshape(30, 32, 2) for k in switch.ARMS)
    np.testing.assert_array_equal(ordinary[:, :16], enriched[:, :16])
    for items, pool in (
        (ordinary, "all"),
        (enriched[:, 16:24], "reversal"),
        (enriched[:, 24:], "hard"),
    ):
        assert set(map(tuple, items.reshape(-1, 2))) == set(map(tuple, pools[pool]))
    with pytest.raises(ValueError, match="Empty hard"):
        switch.batches({**pools, "hard": []}, 42, 1)


def test_flip_payoffs_use_the_selected_base_action(monkeypatch):
    action = np.array([True, False, True])
    x = np.zeros((3, 56, 10))
    x[:, -1, 1] = [0, 1, 2]
    monkeypatch.setattr(switch, "choices", lambda *_: action)

    def check(features, selected, target, indices, seed):
        assert selected.tolist() == action.tolist()
        assert target.tolist() == [-1, -0.5, -0.5]
        return {}

    monkeypatch.setattr(switch, "_fit", check)
    switch.fit({}, x, [1, -0.5, 0.5], 123)
    with pytest.raises(ValueError, match="triples"):
        switch.fit({}, x, [1, -0.5, np.nan], 123)


def test_zero_keeps_the_base_and_action_selects_the_head(monkeypatch):
    a = np.array([False, True])
    x = np.zeros((2, 56, 10))
    monkeypatch.setattr(switch, "choices", lambda *_: a)
    state = {
        k: torch.zeros_like(v).tolist() for k, v in switch._net().state_dict().items()
    }
    state["4.bias"] = [0, 1]
    models = {
        "metadata": {"base_sha256": switch.digest({})},
        "stats": switch.base._normalizer(switch.changes(x)),
        **{k: {"weights": state} for k in switch.ARMS},
    }
    out = switch.predict({}, models, x)
    assert out["base"].tolist() == [False, True]
    for k in switch.ARMS:
        assert out[k].tolist() == [False, False]
    with pytest.raises(ValueError, match="Wrong base"):
        switch.predict({"other": 1}, models, x)


def test_deterministic_fit_and_independent_inference():
    x = np.random.default_rng(40).normal(size=(30, 56, 10))
    y = np.tile([1, -1, 1], 10)
    base = grid.bases()["a"]
    rng = torch.random.get_rng_state()
    models = switch.fit(base, x, y, 123, updates=5)
    assert models == switch.fit(base, x, y, 123, updates=5)
    full = switch.predict(base, models, x)
    idx = [10, 5, 15, 7]
    subset = switch.predict(base, models, x[idx])
    assert torch.equal(rng, torch.random.get_rng_state())
    for k in full:
        np.testing.assert_array_equal(full[k][idx], subset[k])
