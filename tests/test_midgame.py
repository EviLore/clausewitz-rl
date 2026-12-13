"""Invariants of the two-turn prefix, finite replay, and map-level comparisons."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from research.midgame.analysis import measure, reliability, swap_gain
from research.midgame.games import DRAWS, OPTIONS, TURN, cases, config, result, restore, stream, validate
from research.midgame.learn import (CAPACITY, METHODS, divergence, network, predict, retain,
                                     seats, stream as train_stream)
from research.selector.games import world
from research.selector.learn import ORDERS


def test_separate_actor_streams_and_maps():
    maps = cases("train")+cases("test")
    assert len({t["seed"] for t in maps}) == 1040
    numbers = [stream(t, side, draw)+offset for t in maps for side in (0, 1)
               for draw in range(-1, DRAWS[t["split"]]) for offset in range(4)]
    assert len(set(numbers)) == len(numbers)


def test_prefix_cannot_skip_the_decision():
    t = cases("train")[0]
    env = world(t)
    moves = []
    while env.turn < TURN and not env.done:
        moves.append(144)
        env.step(144)
    assert not env.done
    with pytest.raises(ValueError, match="crossed"):
        restore(t, dict(prefix=moves+[144], side=0))
    with pytest.raises(ValueError, match="Incorrect"):
        restore(t, dict(prefix=moves, side=0, image="invented"))


def test_replay_checks_outcomes_and_incomplete_pairs():
    from research.intervention.vision import render
    from research.selector.games import fingerprint

    t = cases("test")[0]
    record = dict(config=config(t), rows=[])
    for side in (0, 1):
        env = world(t)
        prefix = []
        while (env.turn, env.current_player) != (TURN, side):
            prefix.append(144)
            env.step(144)
        image = fingerprint(render(env))
        moves = []
        while not env.done:
            moves.append(144)
            env.step(144)
        trial = dict(moves=moves, **result(env, side))
        record["rows"].append(dict(side=side, prefix=prefix, image=image,
                                   pairs=[[trial for _ in OPTIONS] for _ in range(2)]))
    validate(t, record, replay=True)
    broken = deepcopy(record)
    broken["rows"][1]["pairs"][0][0]["reason"] = "changed"
    with pytest.raises(ValueError, match="failed to replay"):
        validate(t, broken, replay=True)
    record["rows"][0]["pairs"].pop()
    with pytest.raises(ValueError, match="count"):
        validate(t, record)


def test_priority_sampling_keeps_map_pairs_and_drops_early_rows():
    keys = np.random.default_rng(22).random(400)
    ids = np.empty(0, dtype=int)
    for stop in range(100, 401, 100):
        ids = retain(ids, np.arange(stop-100, stop), keys)
        np.testing.assert_array_equal(ids, np.argsort(keys[:stop])[:CAPACITY])
    legal = np.ones(800, dtype=bool)
    idx = seats(ids, legal)
    assert np.array_equal(idx[::2]+1, idx[1::2])
    legal[idx[1]] = False
    assert len(seats(ids, legal)) == 2*CAPACITY-1


@pytest.mark.parametrize("method", METHODS)
def test_no_future_examples_in_checkpoints(method):
    rng = np.random.default_rng(99)
    x = rng.normal(size=(240, 12)).astype(np.float32)
    target = rng.normal(size=len(x))
    legal = np.ones(len(x), dtype=bool)
    a = list(train_stream(x, target, legal, ORDERS["reverse"], method, 44, steps=3))
    x[:60] *= -1
    target[:60] += 20
    b = list(train_stream(x, target, legal, ORDERS["reverse"], method, 44, steps=3))
    for i in range(3):
        for k in a[i]:
            np.testing.assert_array_equal(a[i][k], b[i][k])
    assert any(not np.array_equal(a[-1][k], b[-1][k]) for k in a[-1])


def test_prediction_and_kl_direction():
    model = network(8, 42)
    x = torch.randn(11, 8)
    w = {"x/"+k: a.numpy() for k, a in model.state_dict().items()}
    np.testing.assert_allclose(predict(w, "x", x.numpy()), model(x).detach().numpy(), atol=1e-6)
    old = torch.tensor([.3, -.1])
    new = torch.tensor([.1, .2], requires_grad=True)
    expected = torch.distributions.kl_divergence(
        torch.distributions.Bernoulli(logits=old/.1),
        torch.distributions.Bernoulli(logits=new/.1)).mean()
    loss = divergence(new, old)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert ((new-old)*new.grad > 0).all()


def test_image_swap_conditions_on_eligibility_and_seat_with_duplicate_maps():
    rng = np.random.default_rng(21)
    legal = np.array([True, False, True, True, True, False, False, True, True, True, False, False])
    prob = rng.random(12)
    delta = rng.normal(size=12)
    w = np.array([[1]*6, [0, 2, 1, 3, 0, 0]])
    expected = []
    for row in w:
        ids = np.repeat(np.arange(6), row)
        active = (2*ids[:, None]+np.arange(2)).ravel()
        total = 0
        for i, item in enumerate(active):
            peers = [k for j, k in enumerate(active)
                     if legal[k] and j != i and j%2 == i%2 and j//6 == i//6]
            if legal[item] and peers:
                total += (prob[item]-prob[peers].mean())*delta[item]
        expected.append(total/len(active))
    np.testing.assert_allclose(swap_gain(w, legal, prob, delta, 3), expected)


def test_retention_includes_early_games_and_averages_policies():
    picks = np.zeros((5, 4, 16), dtype=bool)
    picks[:2, -1, 1:4] = True
    q = np.tile([0., 1.], (16, 1))
    q[0] = 1.
    legal = np.arange(16) != 0
    metrics, final, change = measure(picks, q, legal, ORDERS["forward"])
    assert metrics["drift"] == pytest.approx(.4/3)
    assert metrics["changes"] == dict(better=6, worse=0, tied=0)
    assert final.mean() == pytest.approx((1+3*.4)/16)
    assert change.mean() == pytest.approx(.4/4)
    r = reliability(np.repeat(q[:, None], 4, axis=1), legal)
    assert r["eligible"] == 15 and r["independent"] == r["apparent"] == 1


@pytest.mark.parametrize("order", ORDERS.values())
def test_drift_resamples_eligible_denominators_within_each_campaign(order):
    from research.midgame.analysis import drift_samples, flips

    rng = np.random.default_rng(42)
    picks = rng.random((5, 4, 24)) > .6
    legal = np.arange(24) % 3 != 0
    data = flips(picks, order)
    weights = np.array([[1]*12, [0, 2, 1]*4])
    expected = []
    for w in weights:
        ids = np.repeat(np.arange(12), w)
        idx = (2*ids[:, None]+np.arange(2)).ravel()
        expected.append(measure(picks[:, :, idx], np.zeros((24, 2)), legal[idx], order)[0]["drift"])
    actual = drift_samples(weights, legal, order, [data, data-data])
    np.testing.assert_allclose(actual[:, 0], expected)
    np.testing.assert_allclose(actual[:, 1], 0.)


def test_only_memory_distinguishes_replay_runs_after_first_campaign():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(480, 14)).astype(np.float32)
    rewards = rng.normal(size=len(x))
    legal = np.ones(len(x), dtype=bool)
    models = [list(train_stream(x, rewards, legal, ORDERS["forward"], m, 43, steps=5))
              for m in ("anchor", "replay", "sequential", "joint")]
    for other in models[1:]:
        for k in models[0][0]:
            np.testing.assert_array_equal(models[0][0][k], other[0][k])
        assert any(not np.array_equal(models[0][-1][k], other[-1][k]) for k in other[-1])


def test_order_sweep_covers_each_curriculum_once():
    from itertools import permutations
    from clausewitz.llm.route_report import read
    from research.midgame.orders import DEST, METHODS as COMPARED, validate as validate_orders

    rows = read(DEST)
    assert [tuple(r["order"]) for r in rows] == list(permutations(range(4)))
    for row in rows:
        assert set(row["methods"]) == set(COMPARED)
        for r in row["methods"].values():
            assert 0 <= r["score"] <= 1 and 0 <= r["drift"] <= 1
            assert 0 <= r["retention"]+r["acquisition"] <= 1
    with pytest.raises(ValueError, match="curriculum"):
        validate_orders(rows[:-1]+[rows[0]], {})
