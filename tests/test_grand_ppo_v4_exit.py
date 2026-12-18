"""Unit & integration smoke tests for Grand ExIt (v4) search-guided discovery."""

from __future__ import annotations

import copy
import shutil

import numpy as np
import pytest
import torch

from research.grand_ppo import v3, v3_train, v4_exit
from research.grand_ppo.obs import active_corps_info
from research.grand_ppo.plans import GrandPlanPolicy, PlanMemory, decision_state
from research.grand_ppo.v3_bc import _pack_state
from research.grand_ppo.vec_env import VecGrandEnv
from research.independent_v2.scenarios import LOCKED_TEST_SEEDS

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


@node
def test_public_step_metrics_ignore_private_fields():
    with VecGrandEnv(1) as vec:
        vec.reset_one(0, "waterloo", 108001, 0)
        obs = vec.slots[0].obs
        altered = copy.deepcopy(obs)
        for c in altered["corps"]:
            c["goal"] = 999
            c["name"] = "hidden"
        altered["seed"] = 123456
        altered["strategy"]["result"] = {"secret": True}
        assert v4_exit._public_step_metrics(obs, 0) == pytest.approx(
            v4_exit._public_step_metrics(altered, 0)
        )


@node
def test_v4_exit_smoke_demo_free(tmp_path, monkeypatch):
    monkeypatch.setattr(v4_exit, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    monkeypatch.setattr(v3_train, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    monkeypatch.setattr(v3, "JOBS", (("waterloo", 0), ("waterloo", 1)))

    out = tmp_path / "exit_smoke"
    summary = v4_exit.run_exit(
        out,
        n_iters=2,
        seeds_per_iter=1,
        train_start=108001,
        width=8,
        pop_size=4,
        n_gens=1,
        distill_epochs=1,
        val_seeds=[82001],
        device="cpu",
        n_workers=2,
        tag="smoke_exit",
    )
    assert (out / "best_val.pt").exists()
    assert (out / "final.pt").exists()
    assert summary["config"]["is_imitation_control"] is False
    assert summary["cum_sims"] > 0
    assert summary["cum_sim_turns"] > 0
    assert len(summary["history"]) == 2


def test_v4_exit_rejects_locked_test_overlap(tmp_path):
    with pytest.raises(ValueError):
        v4_exit.run_exit(
            tmp_path / "bad_exit",
            n_iters=1,
            seeds_per_iter=1,
            val_seeds=[LOCKED_TEST_SEEDS[0]],
            device="cpu",
        )


@node
def test_v4_exit_coord_paced_search_smoke():
    import numpy as np

    rng = np.random.default_rng(7)
    with VecGrandEnv(2) as vec:
        ex, st = v4_exit.search_episode(
            vec,
            "waterloo",
            108001,
            1,
            policy=None,
            rng=rng,
            review_turns=(1, 2, 40),
            pop_size=4,
            n_gens=1,
            search_mode="coord_paced",
        )
    assert st["sims"] > 0
    assert st["sim_turns"] > st["turns"]
    assert st["site"] == "waterloo" and st["side"] == 1
    assert isinstance(ex, list)


@node
def test_v4_exit_fast_rollout_plan_memory_matches_live_deployment():
    # Verify lightweight active_corps_info updates keep PlanMemory history bit-identical
    # to full per-turn encode_observation updates across 32 turns.
    with VecGrandEnv(1) as vec:
        enc, _ = vec.reset_one(0, "waterloo", 108001, 0)
        slot = vec.slots[0]
        mem_full = PlanMemory()
        mem_fast = PlanMemory()
        h_full = mem_full.observe(slot.obs, enc)
        h_fast = mem_fast.observe(slot.obs, {"corps": active_corps_info(slot.obs, slot.routes)})
        np.testing.assert_array_equal(h_full, h_fast)
        for t in range(1, 33):
            sr = vec._step_one(0, [], "staff")
            if sr["done"]:
                break
            enc = sr["enc"]
            h_full = mem_full.observe(slot.obs, enc)
            h_fast = mem_fast.observe(slot.obs, {"corps": active_corps_info(slot.obs, slot.routes)})
            if t in (16, 32):
                np.testing.assert_array_equal(h_full, h_fast)


@node
def test_v4_exit_distill_kl_mask_imitation_flag_and_validation(tmp_path, monkeypatch):
    # 1. Worker validation and select_metric validation
    monkeypatch.setattr(v4_exit, "JOBS", (("waterloo", 0), ("waterloo", 1), ("austerlitz", 0)))
    with pytest.raises(ValueError):
        v4_exit.run_exit(tmp_path / "bad_w", n_iters=1, seeds_per_iter=1, n_workers=2, device="cpu")
    with pytest.raises(ValueError):
        v4_exit.run_exit(
            tmp_path / "bad_m", n_iters=1, seeds_per_iter=1, n_workers=3, select_metric="max", device="cpu"
        )

    # 2. kl_mask=0 zeroes KL penalty while kl_mask=1 produces strictly positive KL on perturbed ref
    with VecGrandEnv(1) as vec:
        enc, _ = vec.reset_one(0, "waterloo", 108001, 0)
        obs = vec.slots[0].obs
        st = decision_state(obs, enc, PlanMemory().observe(obs, enc), True)
    packed = _pack_state(st)
    act = np.zeros(13, dtype=np.int64)
    base_ex = {
        "state": packed,
        "actions": act,
        "ret": 0.0,
        "margin": 0.0,
        "collapse": 0.0,
        "weight": 1.0,
        "site": "waterloo",
        "side": 0,
    }
    torch.manual_seed(1)
    model_a = GrandPlanPolicy(width=8)
    ref_model = copy.deepcopy(model_a)
    with torch.no_grad():
        for p in ref_model.parameters():
            p.add_(0.25)
    model_b = copy.deepcopy(model_a)

    h_zero = v4_exit.distill_exit(
        model_a,
        [{**base_ex, "kl_mask": 0.0}],
        ref_model=ref_model,
        kl_coef=0.5,
        epochs=1,
        batch_size=1,
    )
    h_one = v4_exit.distill_exit(
        model_b,
        [{**base_ex, "kl_mask": 1.0}],
        ref_model=ref_model,
        kl_coef=0.5,
        epochs=1,
        batch_size=1,
    )
    assert h_zero[0]["kl_loss"] == pytest.approx(0.0)
    assert h_one[0]["kl_loss"] > 0.0

    # 3. bc_replay_examples alone triggers is_imitation_control=True and saves stoch/det best checkpoints
    monkeypatch.setattr(v4_exit, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    monkeypatch.setattr(v3_train, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    monkeypatch.setattr(v3, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    out = tmp_path / "exit_bc_flag"
    summary = v4_exit.run_exit(
        out,
        n_iters=1,
        seeds_per_iter=1,
        train_start=108001,
        width=8,
        pop_size=4,
        n_gens=1,
        distill_epochs=1,
        val_seeds=[82001],
        device="cpu",
        n_workers=2,
        bc_replay_examples=[dict(base_ex)],
        select_metric="det",
    )
    assert summary["config"]["is_imitation_control"] is True
    assert (out / "best_val.pt").exists()
    assert (out / "best_val_stoch.pt").exists()
    assert (out / "best_val_det.pt").exists()
