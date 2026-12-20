"""Unit & smoke tests for Grand ExIt v6 (Stage B: Recurrent Temporal Belief & history-scrambling)."""

from __future__ import annotations

import copy
import shutil

import numpy as np
import pytest
import torch

from research.grand_ppo import v3, v3_bc, v3_eval, v3_train
from research.grand_ppo.plans import (
    BELIEF_DIM,
    BELIEF_SEQ_LEN,
    GrandPlanPolicy,
    GrandRecurrentPlanPolicy,
    PlanMemory,
    batch_states,
    decision_state,
    public_belief_report,
)
from research.grand_ppo.vec_env import VecGrandEnv

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


@node
def test_public_belief_report_ignores_private_state_and_scramble_preserves_current_frame():
    with VecGrandEnv(1) as vec:
        enc, _ = vec.reset_one(0, "waterloo", 114001, 0)
        obs = vec.slots[0].obs
        altered = copy.deepcopy(obs)
        for c in altered["corps"]:
            c["goal"] = 999
            c["name"] = "hidden"
        altered["seed"] = 999999
        altered["winner"] = 1
        altered["strategy"]["result"] = {"secret": True}
        r1 = public_belief_report(obs, enc)
        r2 = public_belief_report(altered, enc)
        assert r1.shape == (BELIEF_DIM,)
        assert np.all(np.isfinite(r1))
        assert float(np.max(np.abs(r1))) <= 2.5
        np.testing.assert_allclose(r1, r2, atol=1e-6)

        # Advance 40 turns to exercise macro + tail window packing (> BELIEF_SEQ_LEN)
        mem = PlanMemory()
        mem.observe(obs, enc)
        for _ in range(39):
            sr = vec._step_one(0, [], "staff")
            if sr["done"]:
                break
            mem.observe(vec.slots[0].obs, sr["enc"])

        seq_intact, len_intact = mem.belief_window(mode="intact")
        seq_scr, len_scr = mem.belief_window(mode="scrambled_past", rng=np.random.default_rng(123))
        seq_cur, len_cur = mem.belief_window(mode="current_only")
        assert seq_intact.shape == (BELIEF_SEQ_LEN, BELIEF_DIM)
        assert int(len_intact) == int(len_scr) == int(len_cur) == min(len(mem.reports), BELIEF_SEQ_LEN)
        L = int(len_intact)
        # Current frame [-1] must be strictly preserved across all ablation modes
        np.testing.assert_array_equal(seq_intact[L - 1], seq_scr[L - 1])
        np.testing.assert_array_equal(seq_intact[L - 1], seq_cur[L - 1])
        # current_only repeats current frame across all valid indices
        for t in range(L):
            np.testing.assert_array_equal(seq_cur[t], seq_intact[L - 1])
        # scrambled_past preserves multiset of past frames while changing order
        assert not np.array_equal(seq_intact[: L - 1], seq_scr[: L - 1])
        np.testing.assert_allclose(seq_intact[: L - 1].sum(axis=0), seq_scr[: L - 1].sum(axis=0), atol=1e-5)


@node
def test_recurrent_zero_init_matches_markov_and_trains_with_causal_bptt():
    with VecGrandEnv(1) as vec:
        enc, _ = vec.reset_one(0, "waterloo", 114001, 0)
        obs = vec.slots[0].obs
        mem = PlanMemory()
        hist = mem.observe(obs, enc)
        b_seq, b_len = mem.belief_window(mode="intact")
        st_m = decision_state(obs, enc, hist, True)
        st_r = decision_state(obs, enc, hist, True, belief_seq=b_seq, belief_len=b_len)

    # Verify _pack_state / _unpack_state roundtrip preserves belief_seq and belief_len
    packed = v3_bc._pack_state(st_r)
    unpacked = v3_bc._unpack_state(packed)
    assert int(unpacked["belief_len"]) == int(b_len)
    np.testing.assert_allclose(unpacked["belief_seq"], b_seq, atol=1e-3)

    torch.manual_seed(7)
    markov = GrandPlanPolicy(width=8).eval()
    rec = GrandRecurrentPlanPolicy(width=8, belief_hidden=16).eval()
    rec.load_markov_weights(markov.state_dict(), zero_init_belief=True)

    with torch.no_grad():
        om = markov(batch_states([st_m], "cpu"), False, sample=lambda l, k, f: l.argmax(-1))
        orr = rec(batch_states([st_r], "cpu"), False, sample=lambda l, k, f: l.argmax(-1))
    torch.testing.assert_close(om["actions"], orr["actions"])
    torch.testing.assert_close(om["logp"], orr["logp"], atol=1e-5, rtol=0)
    torch.testing.assert_close(om["value"], orr["value"], atol=1e-5, rtol=0)

    # Verify padding frames beyond belief_len have zero effect on forward output (exact causal indexing)
    st_pad = copy.deepcopy(st_r)
    st_pad["belief_seq"][int(b_len) :] = 99.0
    with torch.no_grad():
        # Give belief_to_ctx non-zero weights so GRU output actually affects forward pass
        rec.belief_to_ctx.weight.fill_(0.1)
        o1 = rec(batch_states([st_r], "cpu"), False, actions=orr["actions"])
        o2 = rec(batch_states([st_pad], "cpu"), False, actions=orr["actions"])
    torch.testing.assert_close(o1["logp"], o2["logp"], atol=1e-6, rtol=0)
    torch.testing.assert_close(o1["value"], o2["value"], atol=1e-6, rtol=0)


@node
def test_recurrent_ppo_and_checkpoint_reload_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(v3_train, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    monkeypatch.setattr(v3, "JOBS", (("waterloo", 0), ("waterloo", 1)))

    # Save a tiny Markov checkpoint first, then warm-start GrandRecurrentPlanPolicy from it
    mk_path = tmp_path / "markov_init.pt"
    mk = GrandPlanPolicy(width=8)
    torch.save({"config": {"width": 8, "arm": "waypoint-turn"}, "model": mk.state_dict()}, mk_path)

    out = tmp_path / "rec_ppo"
    summary = v3_train.train_v31(
        out,
        "waypoint-turn",
        updates=1,
        seeds_per_update=1,
        width=8,
        epochs=1,
        batch_size=32,
        eval_every=1,
        val_seeds=[82001],
        train_start=114001,
        device="cpu",
        init_ckpt=mk_path,
        kl_coef_start=0.05,
        kl_coef_end=0.02,
        ent_coef=0.0,
        recurrent=True,
        belief_hidden=16,
        belief_mode="intact",
        belief_lr_mult=4.0,
        eval_det_val=True,
    )
    assert summary["config"]["recurrent"] is True
    assert summary["config"]["belief_lr_mult"] == 4.0
    assert summary["history"][0]["belief_ctx_norm"] > 0.0
    assert (out / "best_val.pt").exists()
    assert (out / "best_val_det.pt").exists()
    reloaded, cfg, _sha = v3_eval._load_v3_model(out / "best_val.pt")
    assert isinstance(reloaded, GrandRecurrentPlanPolicy)
    assert cfg["belief_hidden"] == 16
    ev_scr = v3_train.evaluate_vs_staff(
        reloaded, "waypoint-turn", [82001], deterministic=True, belief_mode="scrambled_past"
    )
    assert ev_scr["games"] == 2
