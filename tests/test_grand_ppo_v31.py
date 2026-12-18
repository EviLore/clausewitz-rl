"""Unit & smoke tests for Grand PPO v3.1 per-factor PPO, public potential v3, and BC imitation control."""

from __future__ import annotations

import copy
import shutil

import numpy as np
import pytest
import torch

from research.grand_ppo import v3, v3_bc, v3_eval, v3_train
from research.grand_ppo.plans import (
    DURATIONS,
    GrandPlanPolicy,
    PlanMemory,
    batch_states,
    decision_state,
    public_potential_v3,
)
from research.grand_ppo.vec_env import VecGrandEnv
from research.independent_v2.scenarios import LOCKED_TEST_SEEDS

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


@node
def test_public_potential_v3_ignores_private_state_and_is_bounded():
    with VecGrandEnv(1) as vec:
        enc, _ = vec.reset_one(0, "waterloo", 100001, 0)
        obs = vec.slots[0].obs
        altered = copy.deepcopy(obs)
        for c in altered["corps"]:
            c["goal"] = 999
            c["name"] = "hidden"
            c["role"] = "hidden"
        altered["seed"] = 999999
        altered["winner"] = 1
        altered["strategy"]["result"] = {"secret": True}
        p1 = public_potential_v3(obs, enc)
        p2 = public_potential_v3(altered, enc)
        assert p1 == pytest.approx(p2)
        assert -0.66 <= p1 <= 1.01


@node
@pytest.mark.parametrize("persistent", [False, True])
def test_per_factor_outputs_and_zero_self_kl(persistent):
    with VecGrandEnv(1) as vec:
        enc, _ = vec.reset_one(0, "waterloo", 100001, 0)
        obs = vec.slots[0].obs
        st = decision_state(obs, enc, PlanMemory().observe(obs, enc), True)
    x = batch_states([st, st], "cpu")
    model = GrandPlanPolicy(width=8)
    with torch.no_grad():
        s = model(x, persistent, sample=lambda logits, k, f: logits.argmax(-1), return_dists=True)
    assert s["factor_logp"].shape == (2, 13)
    assert s["factor_valid"].shape == (2, 13)
    assert s["factor_norm_entropy"].shape == (2, 13)
    torch.testing.assert_close(s["factor_logp"].sum(1), s["logp"])
    assert (s["factor_norm_entropy"] >= -1e-6).all()
    assert (s["factor_norm_entropy"] <= 1.0 + 1e-5).all()
    r = model(x, persistent, actions=s["actions"], return_dists=True)
    for lp_a, lp_b in zip(s["dists"], r["dists"], strict=True):
        if lp_a is None:
            assert lp_b is None
        else:
            p = lp_a.exp()
            kl = (p * (lp_a.clamp_min(-100.0) - lp_b.clamp_min(-100.0))).sum(-1)
            torch.testing.assert_close(kl, torch.zeros_like(kl), atol=1e-5, rtol=0)


@node
def test_v3_bc_and_kl_ppo_smoke(tmp_path, monkeypatch):
    # Shrink JOBS to 2 seats on Waterloo for fast CPU integration test
    monkeypatch.setattr(v3_bc, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    monkeypatch.setattr(v3_train, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    monkeypatch.setattr(v3, "JOBS", (("waterloo", 0), ("waterloo", 1)))

    bc_out = tmp_path / "bc"
    bc_sum = v3_bc.train_bc(
        bc_out,
        arm="waypoint-turn",
        width=8,
        n_seeds=1,
        train_start=100001,
        epochs=1,
        batch_size=32,
        val_seeds=[82001],
        device="cpu",
        n_workers=2,
    )
    assert (bc_out / "bc.pt").exists()
    assert bc_sum["demo_stats"]["encoding_coverage"] == pytest.approx(1.0)

    ppo_out = tmp_path / "kl_ppo"
    ppo_sum = v3_train.train_v31(
        ppo_out,
        "waypoint-turn",
        updates=1,
        seeds_per_update=1,
        width=8,
        epochs=1,
        batch_size=32,
        eval_every=1,
        val_seeds=[82001],
        train_start=105001,
        device="cpu",
        init_ckpt=bc_out / "bc.pt",
        kl_coef_start=0.05,
        kl_coef_end=0.01,
    )
    assert (ppo_out / "best_val.pt").exists()
    assert (ppo_out / "final.pt").exists()
    assert np.isfinite(ppo_sum["history"][0]["kl_loss"])
    assert ppo_sum["history"][0]["kl_loss"] >= -1e-6


def test_v31_rejects_locked_test_overlap(tmp_path):
    with pytest.raises(ValueError):
        v3_train.train_v31(
            tmp_path / "bad",
            "waypoint-plan",
            updates=1,
            seeds_per_update=1,
            val_seeds=[LOCKED_TEST_SEEDS[0]],
            device="cpu",
        )
    with pytest.raises(ValueError):
        v3_train.train_v31(tmp_path / "bad0", "waypoint-turn", updates=0, device="cpu")


def test_finish_episode_v31_penalizes_collapse_below_worst_standing_loss():
    # Engine scores early army collapse as 0-0 (margin=0.0); reward must still be strictly
    # worse than the worst possible standing defeat (-8 margin).
    collapsed_steps = [{"turn": 1, "value": 0.0, "phi": 0.0}, {"turn": 40, "value": 0.0, "phi": 0.0}]
    standing_steps = [{"turn": 1, "value": 0.0, "phi": 0.0}, {"turn": 120, "value": 0.0, "phi": 0.0}]
    v3_train._finish_episode_v31(
        collapsed_steps,
        {"reward": -1.0, "margin": 0.0, "collapsed": True, "turns": 45, "site": "waterloo", "side": 0},
    )
    v3_train._finish_episode_v31(
        standing_steps,
        {"reward": -1.0, "margin": -8.0, "collapsed": False, "turns": 120, "site": "waterloo", "side": 0},
    )
    assert collapsed_steps[0]["ret"] < standing_steps[0]["ret"]
    assert collapsed_steps[-1]["ret"] == pytest.approx(-1.50)
    assert standing_steps[-1]["ret"] == pytest.approx(-1.25)
    assert collapsed_steps[0]["ret"] == pytest.approx(-1.50 * (0.995**39))


@node
def test_v3_bc_persistent_arm_durations_interrupts_and_raw_legality(monkeypatch):
    monkeypatch.setattr(v3_bc, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    examples, stats = v3_bc.collect_staff_demos([100001], arm="waypoint-plan", n_workers=2)
    assert examples
    assert stats["raw_legality_rate"] == pytest.approx(1.0)
    assert stats["encoding_coverage"] == pytest.approx(1.0)
    assert stats["raw_staff_orders"] >= stats["staff_orders"]
    assert stats["event_interrupts"] >= 1
    assert v3_bc._gap_to_duration_idx(1) == 0
    assert v3_bc._gap_to_duration_idx(2) == 0
    assert v3_bc._gap_to_duration_idx(4) == 1
    assert v3_bc._gap_to_duration_idx(8) == 2
    assert v3_bc._gap_to_duration_idx(9) == 3


@node
def test_v3_eval_staff_objective_hit_rate_handles_negative_targets(monkeypatch):
    monkeypatch.setattr(v3, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    res = v3_eval._run_fixed_policy("staff", [82009])
    assert res["objective_hit_rate"] > 0.90


@node
def test_evaluate_vs_staff_handles_undersized_vec(monkeypatch):
    monkeypatch.setattr(v3_train, "JOBS", (("waterloo", 0), ("waterloo", 1), ("austerlitz", 0)))
    model = GrandPlanPolicy(width=8)
    with VecGrandEnv(1) as tiny_vec:
        out = v3_train.evaluate_vs_staff(
            model, "waypoint-turn", [82001], deterministic=True, vec=tiny_vec
        )
    assert out["games"] == 3
