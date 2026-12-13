"""Small synthetic checks for full-feedback continual decisions and paired inference."""

from copy import deepcopy

import numpy as np
import pytest

from research.selector.analysis import matrix, other_scores, resamples, swap_mean
from research.selector.features import DIM, compress
from research.selector.games import CHAMPION, OPTIONS, cases, scenario, validate
from research.selector.learn import CAPACITY, ORDERS, ContinualRidge, sample_memory, train_stream, visual


def test_disjoint_maps_and_paired_seats():
    maps = cases("train")+cases("test")+cases("replica")
    assert len({t["seed"] for t in maps}) == 2080
    assert len({scenario(t, s)["learner"] for t in maps for s in (0, 1)}) == 4160
    for t in maps:
        assert scenario(t, 0)["opponent"] == scenario(t, 1)["learner"]


def test_bad_deferral_and_prefix_rejected():
    t = cases("train")[0]
    seats = [dict(**scenario(t, i), prefix=[2][:i], runs=[
        dict(score=i, moves=[2, 3]) for _ in OPTIONS]) for i in (0, 1)]
    record = dict(case=t, options=list(OPTIONS), champion=CHAMPION, seats=seats)
    validate(t, record)
    for j in (0, 1):
        broken = deepcopy(record)
        broken["seats"][j]["runs"][0]["moves"][0] = 1
        with pytest.raises(ValueError):
            validate(t, broken)


def test_accumulated_ridge_equals_joint_and_never_reads_future_rewards():
    rng = np.random.default_rng(97)
    x = rng.normal(size=(240, 12))
    q = rng.integers(2, size=(240, 5)).astype(float)
    fit = ContinualRidge(12, 5)
    joint = fit.update(x, q)
    assert set(vars(fit)) == {"gram", "cross"}
    for order in ORDERS.values():
        models = list(train_stream(x, q, order))
        np.testing.assert_allclose(models[-1], joint, atol=1e-12)
    changed = q.copy()
    changed[60:] = 1-q[60:]
    for method in ("online", "latest", "replay", "pg"):
        a, b = [next(train_stream(x, y, ORDERS["forward"], method)) for y in (q, changed)]
        np.testing.assert_array_equal(a, b)
    idx = sample_memory(60, 2, 44)
    assert len(np.unique(idx)) == 2*CAPACITY and min(idx) >= 120 and max(idx) < 180
    assert np.array_equal(idx[::2]+1, idx[1::2])


def test_within_seat_swap_including_resampled_duplicates():
    rng = np.random.default_rng(2)
    q = rng.integers(2, size=(24, 5))
    picks = rng.integers(5, size=24)
    weights = np.array([[1]*12, [0, 3, 0, 1]*3])
    expected = []
    for w in weights:
        ids = np.repeat(np.arange(12), w)
        idx = (2*ids[:, None]+np.arange(2)).ravel()
        rows = []
        for i, row in enumerate(idx):
            peers = [idx[j] for j in range(24) if i//8 == j//8 and i%2 == j%2 and j != i]
            rows.append(np.mean(q[row, picks[peers]]))
        np.testing.assert_allclose(other_scores(q[idx], picks[idx], 4), rows)
        expected.append(np.mean(rows))
    np.testing.assert_allclose(swap_mean(q, picks, weights, 4), expected)
    assert (next(resamples(3)).reshape(3, 40, 16).sum(axis=2) == 16).all()
    assert (next(resamples(3, n=24)).reshape(3, 40, 24).sum(axis=2) == 24).all()


@pytest.mark.parametrize("order", ORDERS.values())
def test_retention_follows_acquisition_order_and_averages_memory_seeds(order):
    q = np.tile([0., .5, 1.], (8, 1))
    at_acquisition = np.zeros((4, 8), dtype=int)
    for stage, campaign in enumerate(order):
        at_acquisition[stage, 2*campaign:2*campaign+2] = 2
    stats = matrix(q, [at_acquisition, np.ones_like(at_acquisition)], order)
    assert stats["change"] == -.5
    assert stats["final"] == [.25, .5]
    assert stats["per_seed"] == [-1., 0.]
    for stage, campaign in enumerate(order):
        assert stats["scores"][stage][campaign] == .75


def test_visual_preprocessing_is_independent_of_other_images():
    rng = np.random.default_rng(12)
    tokens = rng.normal(size=(9, 9*2560)).astype(np.float32)
    vec = compress(tokens, (np.zeros((tokens.shape[1], 2)), np.array([.3, .9])))
    assert vec.shape == (DIM+2,)
    np.testing.assert_allclose(visual(vec), visual(np.stack([vec, -vec]))[0], atol=1e-7)
    np.testing.assert_allclose(visual(vec)[-2:], [.12, .36])
    assert np.isclose(np.linalg.norm(visual(vec)[:-2]), 1)


@pytest.mark.parametrize("image_only", [True, False])
def test_visual_player_chooses_once_before_seeing_a_move(image_only):
    from research.selector.games import SITES, world
    from research.selector.play import VisualPlayer
    from clausewitz.doctrine import THEATER_ORDER

    calls = []

    def encode(image):
        calls.append(image.size)
        return np.arange(DIM+2, dtype=float)

    class Dummy:
        def act(self, env):
            return 144

    env = world(dict(site=SITES[0], campaign=THEATER_ORDER[0], seed=10))
    policy = np.zeros(((1 if image_only else 7)+DIM+2, len(OPTIONS)))
    agent = VisualPlayer(encode, policy, Dummy(), dict(learner=101, advisor=102), image_only)
    assert agent.act(env) == 144
    env.step(144)
    assert agent.act(env) == 144
    assert calls == [(288, 288)]
    assert agent.executor.option == "defer"


@pytest.mark.parametrize("order", ORDERS.values())
def test_retention_preserves_map_clusters_and_omits_last_task(order):
    from research.selector.retention import retention

    scores = np.zeros((4, 4, 3, 2))
    for stage, campaign in enumerate(order):
        scores[stage, campaign, 1, 0] = .5
    scores[-1, order[-1]] = 1
    scores[-1, order[1], 0, :] = 1
    values = retention(scores.reshape(4, -1), order).reshape(4, 3)
    np.testing.assert_allclose(values[order[-1]], 0)
    np.testing.assert_allclose(values[order[1]], [4/3, -1/3, 0])
    assert np.isclose(values.mean(), (1-3*.25)/9)


@pytest.mark.parametrize(("n", "primary"), [(16, "visual"), (24, "image")])
def test_primary_score_uses_correct_policy_and_swap_pool(n, primary):
    from research.selector.analysis import bootstrap, selected

    rng = np.random.default_rng(22)
    q = rng.integers(2, size=(40*2*n, 5))
    choices = rng.integers(5, size=len(q))
    other = "image" if primary == "visual" else "visual"
    scores = {primary: selected(q, choices), other: q[:, 0]}
    levels, effects = bootstrap(q, scores, choices, count=50, primary=primary)
    assert primary not in effects
    assert effects[other][0] == scores[primary].mean()-scores[other].mean()
    for k, width in (("local", n), ("swap", n*10)):
        expected = other_scores(q, choices, width).mean()
        assert np.isclose(levels[k][0], expected)
        assert np.isclose(effects[k][0], scores[primary].mean()-expected)
