"""Unit & integration smoke tests for Grand ExIt v5 (mode-consistent DAgger-ExIt + demo-free KL-PPO)."""

from __future__ import annotations

import copy
import shutil

import numpy as np
import pytest
import torch

from research.grand_ppo import v3, v3_train, v5_exit
from research.grand_ppo.plans import GrandPlanPolicy, PlanMemory, decision_state
from research.grand_ppo.v3_bc import _pack_state
from research.grand_ppo.vec_env import VecGrandEnv
from research.independent_v2.scenarios import LOCKED_TEST_SEEDS

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


def test_v5_rejects_locked_test_overlap_and_bad_args(tmp_path, monkeypatch):
    monkeypatch.setattr(v5_exit, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    with pytest.raises(ValueError):
        v5_exit.run_exit_v5(
            tmp_path / "locked",
            n_iters=1,
            seeds_per_iter=1,
            val_seeds=[LOCKED_TEST_SEEDS[0]],
            n_workers=2,
            device="cpu",
        )
    with pytest.raises(ValueError):
        v5_exit.run_exit_v5(tmp_path / "bad_w", n_iters=1, seeds_per_iter=1, n_workers=1, device="cpu")
    with pytest.raises(ValueError):
        v5_exit.run_exit_v5(
            tmp_path / "bad_m", n_iters=1, seeds_per_iter=1, n_workers=2, select_metric="max", device="cpu"
        )


@node
def test_v5_distill_stop_balance_recency_and_iter_kl():
    with VecGrandEnv(1) as vec:
        enc, _ = vec.reset_one(0, "waterloo", 110101, 0)
        obs = vec.slots[0].obs
        st = decision_state(obs, enc, PlanMemory().observe(obs, enc), True)
    packed = _pack_state(st)
    stop_act = np.zeros(13, dtype=np.int64)
    active_act = np.zeros(13, dtype=np.int64)
    active_act[0] = 1
    active_act[1] = 2  # hold (untargeted)

    examples = [
        {
            "state": packed,
            "actions": active_act,
            "ret": 1.0,
            "margin": 0.5,
            "collapse": 0.0,
            "weight": 3.0,
            "has_orders": True,
            "iter": 2,
            "site": "waterloo",
            "side": 0,
        }
    ] + [
        {
            "state": packed,
            "actions": stop_act,
            "ret": 1.0,
            "margin": 0.5,
            "collapse": 0.0,
            "weight": 3.0,
            "has_orders": False,
            "iter": 1,
            "site": "waterloo",
            "side": 0,
        }
        for _ in range(10)
    ]

    torch.manual_seed(3)
    model = GrandPlanPolicy(width=8)
    ref = copy.deepcopy(model)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.2)

    hist = v5_exit.distill_exit_v5(
        model,
        examples,
        current_iter=2,
        recency_decay=0.7,
        stop_weight_cap=1.5,
        iter_ref_model=ref,
        iter_kl_coef=0.05,
        epochs=2,
        min_opt_steps=0,
        batch_size=8,
    )
    assert len(hist) == 2
    assert hist[0]["kl_loss"] > 0.0
    assert np.isfinite(hist[-1]["nll"])


@node
def test_v5_exit_and_ppo_refine_smoke_demo_free(tmp_path, monkeypatch):
    monkeypatch.setattr(v5_exit, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))
    monkeypatch.setattr(v3_train, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))
    monkeypatch.setattr(v3, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))

    out = tmp_path / "v5_smoke"
    summary = v5_exit.run_exit_v5(
        out,
        n_iters=2,
        seeds_per_iter=1,
        train_start=110101,
        width=8,
        pop_size=4,
        distill_epochs=1,
        min_opt_steps=0,
        val_seeds=[82001],
        device="cpu",
        n_workers=4,
        review_turns=(1, 40),
        min_interrupt_gap=0,
        ppo_updates=1,
        ppo_train_start=112001,
        tag="smoke_v5",
    )
    assert summary["config"]["is_imitation_control"] is False
    assert (out / "best_val.pt").exists()
    assert (out / "best_val_stoch.pt").exists()
    assert (out / "best_val_det.pt").exists()
    assert (out / "final.pt").exists()
    assert (out / "ppo_refine" / "best_val.pt").exists()
    assert summary["cum_sims"] > 0
    assert summary["cum_sim_turns"] > 0
    assert summary["ppo_refine_summary"]["total_games"] == 4
