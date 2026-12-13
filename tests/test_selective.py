"""Protocol tests that require no neural weights or network access."""

import numpy as np
import pytest

from research.selective.panel import (
    MEMORY, METHODS, POOL, SEEDS, case, curriculum, route_items,
)
from research.selective.retrieve import margins, selectors


def test_training_streams_are_disjoint_and_match_both_start_sides():
    train = [case(c, j, 0).seed for c in range(4) for j in range(6)]
    held = [case(c, j, 0).seed for c in range(4) for j in range(6, 10)]
    streams = [curriculum(train, seed) for seed in SEEDS]
    assert len(set(train + held)) == 40
    assert sorted(x for stream in streams for x in stream) == train
    for stream in streams:
        assert sorted((k-140000)//10000 for k in stream) == [0, 0, 1, 1, 2, 2, 3, 3]
        assert all(b-a == 100 for a, b in zip(stream[::2], stream[1::2], strict=True))


def test_prompt_groups_and_budget_are_exact_and_reproducible():
    assert [(t.side, t.variant) for t in POOL] == [(0, 0), (0, 1), (1, 0), (1, 1)] * 4
    before = np.arange(32, dtype=float).reshape(16, 2)
    for seed in SEEDS:
        plans = selectors(seed, before, np.arange(16))
        assert plans == selectors(seed, before, np.arange(16))
        assert set(plans) == set(METHODS[1:])
        assert all(len(p) == len(set(p)) == 4 and set(p) <= set(MEMORY) for p in plans.values())
        chosen = [POOL[MEMORY.index(k)] for k in plans["balanced"]]
        assert len({t.theater for t in chosen}) == 4
        assert len({(t.side, t.variant) for t in chosen}) == 4
        assert set(plans["uncertainty"]) == set(MEMORY[:4])
        assert set(plans["interference"]) == set(MEMORY[-4:])


def test_ranking_depends_on_predicted_drop_and_absolute_confidence():
    before = np.full((16, 2), 10.)
    before[3:7, 1] = -0.1
    before[0, 0] = -30.
    risk = np.zeros(16)
    risk[5:9] = 2.
    plans = selectors(77, before, risk)
    assert set(plans["uncertainty"]) == set(MEMORY[3:7])
    assert set(plans["interference"]) == set(MEMORY[5:9])
    assert set(selectors(77, before, np.zeros(16))["interference"]) == set(MEMORY[:4])
    risk[0] = np.inf
    with pytest.raises(ValueError):
        selectors(77, before, risk)


def test_signed_margins_account_for_option_order_and_member():
    rows = [dict(margins=[4., -2.]), dict(margins=[-2., 8.])] * 16
    correct = margins(rows)
    assert np.array_equal(correct, np.tile([3., 5.], (16, 1)))
    with pytest.raises(ValueError):
        margins(rows[:-1])


def test_new_prompt_pair_differs_by_one_word_on_both_layouts():
    from research.roadmap.panel import Rivers
    for ordinary in (True, False):
        for side in (0, 1):
            west, east = [route_items(Rivers(POOL[0].theater, side, "river", v,
                                            181000+int(ordinary), ordinary)) for v in (0, 1)]
            for (im, p), (other, q) in zip(west, east, strict=True):
                assert im.tobytes() == other.tobytes()
                assert [s.replace("left third", "right third") for s in p] == q


def test_interference_uses_correct_signed_log_odds_and_honors_ties():
    from research.selective.analysis import association, diagnose

    before = np.ones((16, 2))*10
    drop = np.arange(16)
    after = before.copy()
    after[:, 1] -= drop
    plans = selectors(71, before, drop)
    d = diagnose(before, after, plans, drop, [1]*16)
    assert d["interference_rho"] == 1.
    assert d["uncertainty_rho"] is None
    assert d["selected_drop"]["interference"] == 13.5
    assert np.isclose(association([1, 1, 3], [2, 2, 1]), -1.)


def test_world_bootstrap_and_stream_averaging_keep_paired_questions():
    from research.selective.analysis import contrast, summarize, units

    x = np.zeros((3, 32, 3))
    x[:, 1::4, 0] = 1.
    x[0, 0::4, 0] = 1.
    assert np.all(units(x[0, :, 0], "route") == .5)
    stats = summarize(dict(route=x))["route"]
    assert np.isclose(stats["accuracy"][0], 1/3)
    assert stats["groups"]["bottom_right"] == 1
    assert stats["per_stream"] == [.5, .25, .25]
    assert contrast(dict(route=x), dict(route=x))["route"]["accuracy"] == [0.]*3


def test_recommendation_needs_retention_and_new_skill_and_stream_consistency():
    from research.selective.analysis import passes

    primary = dict(route=dict(accuracy=[.2, .1, .3], per_stream=[.3, .3, 0]),
                   ring=dict(accuracy=[0, -.1, .1]))
    assert passes(primary)
    primary["ring"]["accuracy"][0] = -.01
    assert not passes(primary)
    primary["ring"]["accuracy"][0] = .01
    primary["route"]["per_stream"] = [.6, 0, 0]
    assert not passes(primary)
    primary["route"]["per_stream"] = [.2]*3
    primary["route"]["accuracy"][1] = 0
    assert not passes(primary)


def test_prediction_error_and_constant_rank_roundtrip():
    from research.selective.analysis import check, diagnose

    before = np.ones((16, 2))
    plans = selectors(71, before, np.full(16, 100.))
    d = diagnose(before, before, plans, np.full(16, 100.), [0]*16)
    check(d, dict(d))
    assert d["prediction_mae"] == 100 and d["zero_mae"] == 0
    assert d["interference_rho"] is None
    with pytest.raises(ValueError):
        check(d, dict(d, interference_rho=0))


def test_historical_timing_control_preserves_both_streams():
    from research.intervention.skills import schedule
    from research.selective.stress import history, plans

    keys, parents, _ = history()
    assert set(parents) == {"exposure", "replay"}
    late = plans(keys)
    interleaved = [k for group in schedule("replay", keys) for k in group]
    assert late != interleaved
    assert sorted(late) == sorted(interleaved)
    assert late[-4:] == [k for k in interleaved if k in keys["old"]]
    assert late[:12] == [k for k in interleaved if k in keys["new"]]


def test_boundary_guides_have_same_area_and_preserve_disc_and_ring():
    from clausewitz.game import WargameEnv
    from research.selective.boundary import STYLES, guided

    env = WargameEnv(seed=41)
    uid = env.active_unit().uid
    plain, vertical, horizontal = [np.array(guided(env, uid, style)) for style in STYLES]
    for board, axis in [(vertical, 1), (horizontal, 0)]:
        changed = np.any(plain != board, axis=-1)
        assert changed.sum() == 2*288
        assert set(np.nonzero(changed)[axis]) == {143, 144}
        assert np.all(board[changed] == 255)


def test_boundary_uses_seven_and_eight_as_right_half_and_keeps_pairs():
    from research.selective.boundary import STYLES, summarize

    x = {s: np.ones((16, 3)) for s in STYLES}
    x["plain"][:, 1] = 0.
    x["vertical"][:, 0] = 0.
    stats = summarize(x, x)
    assert stats["eight_minus_seven"] == [1., 1., 1.]
    assert stats["vertical_vs_plain"] == [[-1.]*3, [1.]*3, [0.]*3]
    assert stats["vertical_vs_horizontal"][1] == [0.]*3
