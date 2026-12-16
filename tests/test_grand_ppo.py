"""CPU tests for 64x64 spatial PyTorch PPO specialist baseline."""
import copy
import shutil

import numpy as np
import pytest
import torch

from clausewitz.grand import GrandEnv
from research.grand_ppo.model import GrandSpatialActorCritic
from research.grand_ppo.obs import build_orders_multi, encode_observation, encode_terrain
from research.grand_ppo.train import train
from research.independent.orders import components

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


@node
def test_grand_ppo_public_encoding_ignores_private_and_staff_hints():
    with GrandEnv() as env:
        obs = env.reset(site="waterloo", seed=61001, side=0)
        terrain_ch = encode_terrain(env.terrain["tiles"], obs["width"])
        routes = components(env.terrain["tiles"], obs["width"])
        altered = copy.deepcopy(obs)
        for c in altered["corps"]:
            c["goal"] = 999
            c["name"] = "hidden"
            c["role"] = "hidden"
        altered["winner"] = 1
        altered["seed"] = 99999
        altered["strategy"]["result"] = {"secret": True}

        e1 = encode_observation(obs, terrain_ch, env.terrain["limit"], "waterloo", routes)
        e2 = encode_observation(altered, terrain_ch, env.terrain["limit"], "waterloo", routes)
        assert np.array_equal(e1["spatial"], e2["spatial"])
        assert np.array_equal(e1["glob"], e2["glob"])
        assert np.array_equal(e1["corps_mask"], e2["corps_mask"])
        assert np.array_equal(e1["corps_pos"], e2["corps_pos"])


def test_grand_spatial_model_forward_backward():
    model = GrandSpatialActorCritic(width=32)
    B = 2
    spatial = torch.randn(B, 30, 64, 64)
    glob = torch.randn(B, 15)
    cpos = torch.randint(0, 4096, (B, 16))
    cmask = torch.ones(B, 17, dtype=torch.bool)
    out = model.forward_heads(spatial, glob, cpos, cmask)
    assert out["actor_logits"].shape == (B, 17)
    assert out["value"].shape == (B,)
    mode_logits, target_logits = model.mode_and_target_logits(
        out["ctx"], out["d64"], out["c_feats"], torch.tensor([1, 2])
    )
    assert mode_logits.shape == (B, 7)
    assert target_logits.shape == (B, 4096)
    loss = (
        out["actor_logits"].sum()
        + mode_logits.sum()
        + target_logits.sum()
        + out["value"].sum()
        + out["aux_margin"].sum()
        + out["aux_collapse"].sum()
    )
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@node
def test_grand_ppo_build_orders_multi():
    with GrandEnv() as env:
        obs = env.reset(site="waterloo", seed=61001, side=0)
        terrain_ch = encode_terrain(env.terrain["tiles"], obs["width"])
        routes = components(env.terrain["tiles"], obs["width"])
        enc = encode_observation(obs, terrain_ch, env.terrain["limit"], "waterloo", routes)
        active_slots = sorted(enc["corps"].keys())
        assert len(active_slots) >= 2
        # Pick 2 distinct corps + duplicate + Stop -> must emit exactly 2 unique orders
        a0, a1 = active_slots[0] + 1, active_slots[1] + 1
        orders = build_orders_multi(obs, enc["corps"], [a0, a1, a0, 0], [0, 1, 0, 0], [10, 20, 30, 0])
        assert len(orders) == 2
        assert orders[0]["c"] != orders[1]["c"]
        # Stop at index 0 halts immediately
        assert build_orders_multi(obs, enc["corps"], [0, a0, a1, 0], [0, 0, 0, 0], [0, 10, 20, 0]) == []


@node
def test_grand_ppo_smoke_train_step(tmp_path):
    summary = train(
        tmp_path,
        updates=1,
        n_envs=2,
        steps_per_update=8,
        ppo_epochs=1,
        minibatch_size=8,
        max_orders=4,
        eval_seeds=1,
    )
    assert (tmp_path / "grand_ppo_v2.pt").exists()
    assert (tmp_path / "summary_v2.json").exists()
    assert summary["max_orders"] == 4
    assert summary["total_steps"] == 16
    assert 0.0 <= summary["final_eval"]["overall_score"] <= 1.0
