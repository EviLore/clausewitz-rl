"""The move policy must train on legal choices, preserve pairing and use only fitting returns."""

from copy import deepcopy

import numpy as np
import pytest

from clausewitz.game import HOLD
from clausewitz.obs import to_canonical_hex
from research.direct.analysis import interval, summarize
from research.direct.arena import PLAYERS, check_choice, keys, query
from research.direct.games import AUDIT, FIT, WINDOW, active, legal, replay, rewards, seed, tasks, world
from research.direct.learn import plan
from research.direct.play import exhibition
from research.direct.policy import BETA, cells, image, objective, signature


def test_panel_streams_and_full_match_separation():
    cases = tasks("train") + tasks("test") + [exhibition(i) for i in range(4)]
    assert len({case["seed"] for case in cases}) == 84
    streams = [
        seed(t, side, j) + offset
        for t in cases
        for side in (0, 1)
        for j in [*range(1 + WINDOW), *range(10, 10 + FIT + AUDIT)]
        for offset in range(4)
    ]
    assert len(set(streams)) == len(streams)


def test_direct_orientation_hold_and_visual_control():
    env = world(tasks("train")[0])
    for side in (0, 1):
        while env.current_player != side:
            env.step(HOLD)
        idx = cells(env)
        assert idx[-1] == to_canonical_hex(env.active_unit().pos, side)
        assert idx[:-1] == [to_canonical_hex(a, side) for a in legal(env)[:-1]]
        assert len(set(idx)) == len(legal(env))
        assert signature(env) != signature(env, True)
        for mask in (False, True):
            pixels = image(env, mask)
            assert pixels.size == (384, 384)
            marked = [
                h
                for h in range(144)
                if pixels.getpixel((h % 12 * 32 + 1, h // 12 * 32 + 1)) == (0, 213, 165)
            ]
            assert marked == sorted(idx)


def test_prefix_and_action_verification(monkeypatch):
    t = tasks("test")[0]
    env = world(t)
    moves = []
    while not active(env, 0):
        env.step(HOLD)
        moves.append(HOLD)
    assert active(replay(t, moves, 0), 0)
    with pytest.raises(ValueError):
        replay(t, moves + [HOLD], 0)
    monkeypatch.setattr(
        "research.direct.arena.predict", lambda policy, e, masked: list(range(len(legal(e))))
    )
    row = query(None, env)
    assert row["pick"] == HOLD
    check_choice(env, row)
    with pytest.raises(ValueError):
        check_choice(env, row, True)
    with pytest.raises(ValueError):
        check_choice(env, dict(row, pick=legal(env)[0]))


def test_no_audit_leakage_and_no_future_replay():
    record = dict(trials=[[dict(score=float(j % 2)) for j in range(FIT + AUDIT)] for _ in range(3)])
    changed = deepcopy(record)
    changed["trials"][1][-1]["score"] = 0.0
    np.testing.assert_array_equal(rewards(changed), rewards(record))
    assert not np.array_equal(rewards(changed, True), rewards(record, True))
    groups = [list(range(20 * i, 20 * i + 12)) for i in range(4)]
    for st in range(4):
        rehearsed = plan(groups[: st + 1], "replay")
        assert rehearsed == plan(groups[: st + 1], "readout")
        current = plan(groups[: st + 1], "sequential")
        assert len(rehearsed) == len(current) == 8
        assert all(k // 20 == st for batch in current for k in batch)
        assert all(k // 20 <= st for batch in rehearsed for k in batch)
        assert sum(k // 20 < st for batch in rehearsed for k in batch) == (3 if st else 0)


def test_map_bootstrap_and_comparisons_include_early_games():
    assert interval([0.0, 1.0] * 40) == [0.5] * 3
    data = {
        name: [dict(moves=[] if k % 2 == 0 else [HOLD], games=[dict(score=k % 2)]) for k in keys(name)]
        for name in PLAYERS
    }
    result = summarize(data)
    assert result["stats"]["replay"] == [0.5] * 3
    assert result["behavior"]["replay"]["positions"] == 40
    assert result["gains"]["champion"] == [0.0] * 3
    assert result["retention"]["difference"] == [0.0] * 3


def test_direct_exact_multiaction_gradient():
    mx = pytest.importorskip("mlx.core")
    q = [0.0, 0.25, 1.0]
    z = mx.array([-0.5, 0.5, 2.0])
    p = np.exp(np.asarray(z))
    p /= p.sum()
    adj = np.array(q) - BETA * np.log(3 * p)
    expected = -p * (adj - np.dot(p, adj))
    grad = mx.grad(lambda x: objective(x, q)[0])(z)
    np.testing.assert_allclose(np.asarray(grad), expected, atol=2e-6)
    assert abs(grad.sum().item()) < 1e-6


def test_palette_check_is_involutive_and_keeps_the_action_overlay():
    from research.direct.policy import swap_colors

    env = world(tasks("test")[0])
    full = image(env)
    changed = image(env, "swap")
    assert changed.tobytes() != full.tobytes()
    assert swap_colors(changed).tobytes() == full.tobytes()
    for cell in cells(env):
        assert changed.getpixel((cell % 12 * 32 + 1, cell // 12 * 32 + 1)) == (0, 213, 165)
