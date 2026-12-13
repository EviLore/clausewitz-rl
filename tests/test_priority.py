"""Checks for reward-based memory, matched compute, and map-level inference."""

import numpy as np
import pytest

from research.midgame.games import cases, stream
from research.midgame.learn import CAPACITY, stream as baseline
from research.priority.analysis import compare, evidence
from research.priority.games import AUDIT, panel
from research.priority.learn import Admission, METHODS, ORDERS, fit, signals


def test_new_maps_and_audit_draws_are_disjoint():
    original = {t["seed"] for t in cases("train")+cases("test")}
    new = {t["seed"] for t in panel()}
    assert len(new) == 800 and not original & new
    for t in cases("train"):
        seeds = [stream(t, s, j)+offset for s in (0, 1)
                 for j in (-1, 0, 1, 2, 3, *AUDIT) for offset in range(4)]
        assert len(set(seeds)) == len(seeds)


def test_sign_agreement_is_required_and_both_seats_use_one_slot():
    x = np.zeros((8, 4, 2))
    x[0, :2, 1] = 1
    x[3, :, 0] = 1
    x[4, :2, 0], x[4, 2:, 1] = 1, 1
    x[6, :, 1] = .5
    np.testing.assert_array_equal(signals(x), [[1]*4, [5, 9, 1, 5], [1, 9, 1, 5]])


@pytest.mark.parametrize("method", METHODS)
def test_streaming_reservoir_equals_global_weighted_ranks(method):
    rng = np.random.default_rng(100)
    x = rng.integers(0, 2, (800, 4, 2))
    u = rng.random(400)
    admission = Admission(method)
    memory = np.empty(0, dtype=int)
    for j in range(4):
        block = j*100+np.arange(100)
        memory = admission.update(memory, block, u[block], x[j*200:(j+1)*200])
        rate = signals(x[:(j+1)*200])[METHODS.index(method)]
        best = np.argsort(-np.log1p(-u[:len(rate)])/rate)[:CAPACITY]
        np.testing.assert_array_equal(memory, best)
        assert len(admission.keys) == CAPACITY


def test_matched_uniform_fits_and_no_lookahead():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(480, 22)).astype(np.float32)
    q = rng.integers(0, 2, size=(480, 4, 2))
    valid = np.ones(len(x), dtype=bool)
    order = (2, 0, 3, 1)
    y = (q[:, :, 1]-q[:, :, 0]).mean(axis=1)
    ref = list(baseline(x, y, valid, order, "anchor", 44, steps=6))
    changed = q.copy()
    changed[120:240] = 0
    for method in METHODS:
        models, memories = fit(x, q, valid, order, 44, method, steps=6)
        future, other = fit(x, changed, valid, order, 44, method, steps=6)
        for j in range(3):
            np.testing.assert_array_equal(memories[j], other[j])
            for k in ref[j]:
                np.testing.assert_array_equal(models[j][k], future[j][k])
        for j in range(4 if method == "uniform" else 1):
            for k in ref[j]:
                np.testing.assert_allclose(models[j][k], ref[j][k], atol=1e-6)


def test_signed_audit_counts_early_slots_and_only_used_buffers():
    training = np.array([1., 0., -1., -1.])
    heldout = np.array([-.5, 1., -1., -1.])
    result = evidence(training, heldout, np.array([[[0], [0], [0], [1]]]))
    assert result == dict(apparent=.5, fresh=-.25, counts=[3, 0])


def test_all_orders_collapse_before_resampling_and_retention_is_a_difference():
    rng = np.random.default_rng(17)
    q = rng.random((16, 2))
    actions = rng.random((len(ORDERS), len(METHODS), 5, 4, 16)) > .5
    rows, values = compare(actions, q, np.ones(16, dtype=bool))
    assert all(a.shape == (8,) for a in values.values())
    for m in METHODS:
        np.testing.assert_allclose(values[m+"_earlier"]-values[m+"_acquired"], values[m+"_retention"])
        assert np.isclose(values[m+"_score"].mean(), np.mean([r["methods"][m]["score"] for r in rows]))
