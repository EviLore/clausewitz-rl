"""Continual Qwen reward, replay, score and attribution checks without model downloads."""

from types import SimpleNamespace

import numpy as np
import pytest

from clausewitz.llm.choice_probe import ChoiceModel, decision
from research.midgame.games import cases
from research.priority.games import panel as earlier
from research.qwenrl.analysis import estimates, score_at, stages
from research.qwenrl.board import LABELS, question
from research.qwenrl.diagnose import assemble
from research.qwenrl.games import PER, panel
from research.qwenrl.learn import BETA, TEMP, curriculum, tempered
from research.qwenrl.score import required


def test_nonoverlapping_map_panels():
    previous = {t["seed"] for t in cases("train")+cases("test")+earlier()}
    seeds = {t["seed"] for t in panel()}
    assert len(seeds) == 800 and seeds.isdisjoint(previous)


def test_replay_is_causal_and_only_includes_trained_seats():
    scores = {i: [0., float(i%5 != 0)] for i in range(800)}
    samples = {i: [q]*4 for i,q in scores.items()}
    plan = curriculum(scores, samples)
    assert curriculum(scores, samples) == plan
    seen, memory = set(), set()
    for j, stage in enumerate(plan):
        positions = [i for pair in stage["pairs"] for i in pair]
        assert len(set(positions)) == len(positions) == 32
        assert all(i%5 for i in positions)
        fresh = {i for i in positions if i//200 == j}
        assert len(fresh) == (24 if j else 32)
        for i in set(positions)-fresh:
            assert i in seen and i//2 in memory
        seen.update(fresh)
        memory = set(stage["memory"])
        assert len(memory) <= 48 and memory <= {i//2 for i in seen}
    assert len(seen) == 104
    for i in range(600, 800):
        scores[i] = [1., 0.]
        samples[i] = [scores[i]]*4
    assert curriculum(scores, samples)[:3] == plan[:3]


def test_counterbalancing_and_tie_break():
    for rev in (False, True):
        prompt = question("example", 1, rev)
        assert f"A. {LABELS[rev]}\nB. {LABELS[not rev]}" in prompt
        assert "second" in prompt
    assert decision([4., 3.]) == decision([3., 3.]) == 0
    assert decision([-4., -3.]) == 1


def test_reduced_inference_preserves_all_scores():
    tied = dict(pairs=[[dict(score=1.), dict(score=0.)], [dict(score=0.), dict(score=1.)]])
    unequal = dict(pairs=tied["pairs"][:1])
    for j in range(4):
        for stage in range(5):
            assert not required(stage, j, dict(early={}))
            assert required(stage, j, tied) == (stage == 4)
            assert required(stage, j, unequal) == (stage in stages(10*j))
    assert score_at([.5, .5], None) == .5
    assert score_at([0., 1.], dict(choice=0, head_choice=1), "head_choice") == 1.
    with pytest.raises(ValueError):
        score_at([0., 1.], None)


def test_shuffle_conditions_on_seat_and_excludes_self():
    action = np.tile([0, 1, 1, 0], 400)
    eligible = np.ones(len(action), dtype=bool)
    q = np.stack([1-action, action], axis=1)
    values = dict(final=np.ones(len(action)), initial=q[:, 0], center=q[:, 0],
                  greedy=q[:, 1], head=q[:, 0])
    stats = estimates(values, q, eligible, action, 50)
    assert stats["final"] == [1., 1., 1.]
    assert stats["gain_vs_initial"] == [.5]*3
    assert stats["gain_vs_swap"][0] == pytest.approx((PER/2)/(PER-1))
    assert stats["swap"][0] == pytest.approx((PER/2-1)/(PER-1))


def test_reset_only_intended_component():
    v, l = "vision_tower.merger.w", "language_model.layers.31.lora_a"
    before, after = {v: 0, l: 1}, {v: 2, l: 3}
    assert assemble(before, after, "projector") == {v: 2, l: 1}
    assert assemble(before, after, "lora") == {v: 0, l: 3}
    assert assemble(before, after, "joint") == after
    with pytest.raises(ValueError):
        assemble(before, {l: 3}, "lora")
    with pytest.raises(ValueError):
        assemble(before, after, "unknown")


def test_mlx_reward_gradient_and_cache_guard():
    mx = pytest.importorskip("mlx.core")
    zero = mx.array(0.)
    for returns, direction in [([1., 0.], -1), ([0., 1.], 1)]:
        grad = mx.grad(lambda gap: tempered(gap, 0., returns, BETA)[0])(zero)
        assert grad.item() == pytest.approx(direction/(4*TEMP), abs=1e-6)
    with pytest.raises(ValueError, match="projector"):
        ChoiceModel.margin(None, SimpleNamespace(training=True),
                           dict(input_ids=mx.array([[1]])), image_features=zero)


def test_rank_uses_opposing_winners_in_same_seat_and_weights_both_maps():
    from research.qwenrl.ranking import pairs, rank_scores

    adv = np.array([1, -1, -1, -1, -1, 0, 1, 1, 1, 0, 1, 1])
    a, b = pairs(adv, 3)
    assert a.tolist() == [0, 0] and b.tolist() == [2, 4]
    logits = np.zeros((len(adv), 2))
    logits[2, 1], logits[4, 1] = -1., 1.
    scores = rank_scores(np.array([[1, 3, 1, 1, 1, 1]]), a, b, logits)
    np.testing.assert_allclose(scores, [[.5, .75]])


def test_sampling_uses_training_temperature_and_keeps_ties():
    from research.qwenrl.ranking import measurements

    signs = np.tile([1, 1, -1, -1, 0, 0, -1, 1], 200)
    logits = np.stack([signs*0., signs*TEMP*np.log(3.)], axis=1)
    q = np.stack([.5-.5*signs, .5+.5*signs], axis=1)
    logits[signs == 0, 0] = np.nan
    stats = measurements(q, np.ones(len(signs), dtype=bool), logits, 12)["estimates"]
    assert stats["change"][0] == pytest.approx(.75*.25)
    assert stats["final_auc"] == [1.]*3
    assert stats["initial_auc"] == [.5]*3


def test_mlx_weight_count_distinguishes_trainable_from_changed():
    mx = pytest.importorskip("mlx.core")
    from research.qwenrl.diagnose import compare_weights

    x = mx.array([1., 0., 1.], dtype=mx.bfloat16)
    y = mx.array([1., .5, 1.], dtype=mx.bfloat16)
    stats = compare_weights({"v": x}, {"v": y})["v"]
    assert stats["count"] == 3 and stats["changed"] == 1
    assert stats["norm"] == pytest.approx(.5, abs=1e-6)
