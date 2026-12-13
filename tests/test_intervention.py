"""Offline protocol tests for midgame visual continual learning."""

from copy import deepcopy

import numpy as np
import pytest

from clausewitz.game import WargameEnv
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from research.intervention.analysis import diagnostic, evaluate
from research.intervention.diagnostics import ridge, selection
from research.intervention.games import TURN, branch, cases, restore_world, start
from research.intervention.learn import ENTROPY, ORDERS, batches, gradient
from research.intervention.skills import ring_pair, schedule
from research.intervention.vision import prompt, render


def test_separate_streams_and_exact_context_matches():
    seeds, worlds = set(), set()
    for split, n in (("train", 128), ("test", 64)):
        trials = cases(split)
        assert len(trials) == n
        for c in trials:
            assert c.seed not in worlds
            worlds.add(c.seed)
            streams = {s + offset for s in c.streams() for offset in (0, 7, 11)}
            assert len(streams) == 3 * len(c.streams()) and not streams & seeds
            seeds.update(streams)
    held = cases("test")
    for a, b in zip(held[::2], held[1::2], strict=True):
        assert prompt(a) == prompt(b)
        assert a.seed != b.seed and a.site == b.site and a.side == b.side


def test_midgame_prefix_fork_and_replay():
    player = HierarchicalStaffAgent(RuleBasedStaffBackend())
    for case in cases("test")[0:4:2]:
        world, history = start(case, player)
        assert world.turn == TURN and world.current_player == case.side
        restored = restore_world(case, history)
        assert np.array_equal(render(world), render(restored))
        before = deepcopy(world.rng.bit_generator.state)
        for i in range(3):
            result = branch(world, player, i, 814)
            assert result == branch(restored, player, i, 814)
            assert result["turn"] and result["length"] >= len(result["turn"])
        assert before == world.rng.bit_generator.state and player.bias_strength == 1.25
        with pytest.raises(ValueError, match="intervention point"):
            restore_world(case, dict(history, prefix=history["prefix"][:-1]))


def test_hidden_units_are_absent_and_ring_swap_is_local():
    env = WargameEnv(seed=501)
    img = np.asarray(render(env))
    enemy = next(u for u in env.alive_units(1) if not env.visible_units(0)[u.uid])
    enemy.alive = False
    assert np.array_equal(img, render(env))
    left, right = ring_pair(env)
    delta = np.any(np.asarray(left) != np.asarray(right), axis=-1)
    tiles = delta.reshape(12, 24, 12, 24).any(axis=(1, 3))
    assert tiles[:, :6].sum() == tiles[:, 6:].sum() == 1


def test_exact_return_gradient_matches_finite_differences():
    z = np.array([[.2, -.6, 1.1]])
    rewards = np.array([[.125, .375, .625]])

    def value(x):
        p = np.exp(x) / np.exp(x).sum()
        return (p * (rewards - ENTROPY * np.log(p))).sum()

    numeric = [(value(z + d) - value(z - d)) / 2e-6 for d in 1e-6*np.eye(3)]
    assert np.allclose(gradient(z, rewards)[0], numeric, atol=1e-8)
    assert np.allclose(gradient(z, rewards), gradient(z + 100, rewards + .5))


def test_replay_draws_are_bounded_and_past_only():
    for order in ORDERS.values():
        replay = list(batches("replay", order, 41))
        plain = list(batches("sequential", order, 41))
        for i, ((rows, pool), (original, _)) in enumerate(zip(replay, plain, strict=True)):
            assert rows.shape == original.shape == (64, 8)
            assert len(set(pool)) == i * 4
            assert np.array_equal(rows[:, :6], original[:, :6])
            assert set(original.flatten() // 32) == {order[i]}
            if i:
                assert set(rows[:, -2:].flat).issubset(pool)
                assert set(np.array(pool) // 32) == set(order[:i])
            else:
                assert np.array_equal(rows, original)


def test_swap_uses_same_context_and_keeps_all_seeds():
    x = np.column_stack([np.ones(64), np.tile([1., -1.], 32)])
    weights = np.zeros((5, 4, 2, 3))
    weights[:, :, 1] = [1., -1., 0.]
    q = np.tile([[1., 0., 0.], [0., 1., 0.]], (32, 1))
    stats, scores = evaluate(q, dict(projector=x, context=x[:, :1]), weights,
                             ORDERS["forward"], "replay")
    assert scores.shape == (64,) and np.all(scores == 1.)
    assert stats["vs_swap"] == [1., 1., 1.]
    assert stats["gray"][0] == .5 and stats["retention"][0] == 0.
    assert len(stats["seed_scores"]) == 5


def test_independent_draws_expose_pure_selection_noise():
    scores = np.array([[[1., 0., 0.], [0., 1., 0.]]] * 64)
    apparent, fresh, n = selection(scores, 1, 0)
    assert n == 2 and np.all(apparent == .5) and np.all(fresh == -.5)
    trace = dict(config=dict(case=dict(site="waterloo")), history=dict(skipped=[]),
                 results=[[dict(turn=[0, i]) for i in range(3)]] * 2)
    stats = diagnostic(scores, [trace]*64, 0)
    assert stats["in_sample_gain"][0] == .5 and stats["held_out_gain"][0] == -.5
    assert stats["first"] == 0. and stats["turn"] == stats["terminal"] == 1.
    tied = np.full((2, 3, 3), .5)
    assert all(np.all(v == 0) for v in selection(tied, 2, 0)[:2])


def test_action_value_estimator_agrees_with_primal_solution():
    rng = np.random.default_rng(401)
    x, y, z = rng.normal(size=(10, 7)), rng.normal(size=(10, 3)), rng.normal(size=(5, 7))
    primal = z @ np.linalg.solve(x.T @ x + .1*np.eye(7), x.T @ y)
    assert np.allclose(ridge(x, y, z, .1), primal)


def test_projector_replay_matches_new_examples_in_exposure_control():
    keys = {"new": list(range(16)), "old": list(range(100, 104))}
    a, b, c = (list(schedule(arm, keys)) for arm in ("sequential", "replay", "exposure"))
    for i in range(4):
        assert a[i][:3] == b[i][:3] == c[i]
        assert b[i][-1] == 100 + i and a[i][-1] == 4*i + 3


def test_held_out_flank_change_preserves_all_pixels_and_labels():
    from research.intervention.confirm import routes
    panel = routes()
    assert len(panel) == 64
    for k in range(131000*4, 131016*4, 2):
        for (im, west), (same, east) in zip(panel[k], panel[k+1], strict=True):
            assert west != east and im.tobytes() == same.tobytes()
            assert [p.replace("left third", "right third") for p in west] == east


def test_selection_curve_matches_exhaustive_tiny_example():
    scores = np.array([[[1., 1., 0.], [0., 1., .5], [1., 0., 0.]]])
    apparent, fresh, n = selection(scores, 1, 2)
    # Selecting on draw one splits equally between actions zero and one.
    assert n == 3 and np.isclose(apparent[0], (1. + .5 + 1.) / 3)
    assert np.isclose(fresh[0], (.25 + .5 + .25) / 3)
    with pytest.raises(ValueError):
        selection(scores, 3, 2)


def test_eight_pair_monitors_use_initial_margins_and_whole_pairs():
    from research.intervention.monitor import audit, monitors

    margins = np.tile([[4., -4.], [-4., 4.]], (64, 1, 1))
    margins[1::8, 1] = [-.1, .1]
    probes = monitors(margins)
    start = np.ones((64, 2), dtype=bool)
    end = start.copy()
    end[1::8] = False
    result = audit(start, end, probes)
    assert result["detected"] == dict(first=0, balanced=4, weakest=16)
    assert result["uniform_expected"] == 2
    assert result["uniform_miss"] == (7 / 8)**8
    assert result["affected_pairs"] == 8
    assert audit(end, start, probes)["gained"] == 16


def test_archive_verification_includes_nested_diagnostics():
    from research.intervention.analysis import check

    check({"grid": [{"values": [1, 2]}]}, {"grid": [{"values": [1, 2]}]})
    with pytest.raises(AssertionError):
        check({"grid": [{"values": [1, 2]}]}, {"grid": [{"values": [1, 3]}]})
    with pytest.raises(ValueError):
        check({"grid": [{"value": 1}]}, {"grid": []})


def test_frozen_opening_table_routes_to_offered_flank_and_shares_default():
    from research.intervention.transfer import actions, config, values

    q = np.arange(16*2*2*3).reshape(16, 2, 2, 3)
    picks = np.zeros((16, 2, 2, 2), dtype=int)
    picks[..., 1] = 1
    scores = values(q, picks)
    assert scores.shape == picks.shape
    assert np.array_equal(scores[:, :, 0, 0], scores[:, :, 1, 0])
    assert np.array_equal(scores[:, :, 0, 0], q[:, :, 0, 0])
    assert np.array_equal(scores[:, :, 0, 1], q[:, :, 1, 1])
    assert np.array_equal(scores[:, :, 1, 1], q[:, :, 1, 2])
    assert [a.sector for a in actions(0, 0)] == ["CENTER", "WEST", "EAST"]
    seeds = [seed + offset for i in range(16) for side in (0, 1)
             for seed in config(i, side)["seeds"] for offset in (0, 7, 11)]
    assert len(set(seeds)) == len(seeds) == 16 * 2 * 32 * 3
