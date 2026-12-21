"""Unit & smoke tests for Grand ExIt v7 (non-stationary deceptive opponents & opp_sampler hook)."""

from __future__ import annotations

import shutil

import pytest
import torch

from research.grand_ppo import v3, v3_train
from research.grand_ppo.plans import GrandRecurrentPlanPolicy
from research.grand_ppo.v7_scale import DECEPTIVE_STYLES, ScriptedNonStationaryOpponent
from research.grand_ppo.vec_env import VecGrandEnv

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


@node
def test_nonstationary_opponents_emit_legal_orders_and_pivot():
    with VecGrandEnv(1) as vec:
        for style in DECEPTIVE_STYLES:
            _enc, opp_enc = vec.reset_one(0, "austerlitz", 113601, 0)
            opp = ScriptedNonStationaryOpponent(style=style, pivot_turn=2, cadence=1)
            o1 = opp.decide_orders(vec.slots[0].opp_obs, opp_enc)
            assert o1 == "staff" or isinstance(o1, (dict, list))
            sr = vec._step_one(0, [], o1)
            assert "done" in sr
            o2 = opp.decide_orders(vec.slots[0].opp_obs, sr["enc_opp"])
            assert o2 == "staff" or isinstance(o2, (dict, list))
            if style in ("feint_west_pivot_east", "feint_east_pivot_west"):
                assert isinstance(o1, dict) and isinstance(o2, dict) and o1["focus"] != o2["focus"]


@node
def test_train_v31_supports_custom_nonstationary_opp_sampler(tmp_path, monkeypatch):
    monkeypatch.setattr(v3_train, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))
    monkeypatch.setattr(v3, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))
    init_p = tmp_path / "rec_init.pt"
    pol = GrandRecurrentPlanPolicy(width=8, belief_hidden=16)
    torch.save(
        {"config": {"width": 8, "arm": "waypoint-turn", "recurrent": True, "belief_hidden": 16}, "model": pol.state_dict()},
        init_p,
    )

    def sampler(u, env_i, rng):
        if env_i % 2 == 0:
            return None, None
        return None, ScriptedNonStationaryOpponent(style="feint_west_pivot_east", pivot_turn=10, cadence=4)

    out = tmp_path / "v7_ns_smoke"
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
        train_start=113601,
        device="cpu",
        init_ckpt=init_p,
        kl_coef_start=0.05,
        kl_coef_end=0.02,
        ent_coef=0.0,
        recurrent=True,
        belief_hidden=16,
        belief_mode="intact",
        opp_sampler=sampler,
    )
    assert summary["best_val_score"] >= 0.0
    assert (out / "best_val.pt").exists()
