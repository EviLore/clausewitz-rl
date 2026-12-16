"""Unit tests for independent v2: zero-leakage obs, GAE, MasterAdamW, spatial decoder, order grammar."""
import copy
import shutil

import numpy as np
import pytest

from clausewitz.grand import GrandEnv
from research.independent.observation import terrain_image
from research.independent_v2.observation import draw_v2, prompt_v2
from research.independent_v2.orders import CELLS, HORIZON, MAX_CORPS, MAX_UNITS, categorical_v2, components, decode_v2
from research.independent_v2.train import compute_gae

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


@node
def test_v2_observation_ignores_private_and_staff_hints():
    with GrandEnv() as env:
        obs = env.reset(site="waterloo", seed=71001)
        terrain = terrain_image(env.terrain["tiles"], obs["width"])
        altered = copy.deepcopy(obs)
        for c in altered["corps"]:
            c["goal"] = 333
            c["name"] = "secret"
            c["role"] = "secret"
        altered["winner"] = 1
        altered["seed"] = 999
        altered["strategy"]["result"] = {"secret": True}

        assert prompt_v2(obs, 108) == prompt_v2(altered, 108)
        im1 = np.asarray(draw_v2(obs, terrain))
        im2 = np.asarray(draw_v2(altered, terrain))
        assert im1.shape == (384, 384, 3)
        assert np.array_equal(im1, im2)

        blank = np.asarray(draw_v2(obs, terrain, board_mode="blank"))
        shuf = np.asarray(draw_v2(obs, terrain, board_mode="shuffled", seed=71001))
        assert np.all(blank == 96)
        assert not np.array_equal(im1, shuf)


@node
def test_v2_orders_disable_schedule_and_track_per_factor_logps():
    rng = np.random.default_rng(7)
    n = MAX_CORPS + MAX_UNITS
    logits = {k: np.zeros(s) for k, s in dict(kind=(1, 3), actor=(1, n), mode=(n, 7),
              date=(n, HORIZON), target=(n, CELLS), later=(n, 2)).items()}
    with GrandEnv() as env:
        obs = env.reset(site="austerlitz", seed=71002)
        routes = components(env.terrain["tiles"], obs["width"])
        for _ in range(25):
            flps = []
            orders, trace = decode_v2(
                obs, routes, env.terrain["limit"], categorical_v2(logits, rng, flps),
                allow_schedule=False, max_orders=2,
            )
            assert len(orders) <= 2
            assert all("at" not in o for o in orders)
            assert len(flps) == len(trace)
            assert np.isclose(sum(flps), -sum(np.log(len(p.valid)) for p in trace))


def test_gae_terminal_reward_and_discounting():
    adv, ret = compute_gae([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], gamma=0.9, lam=1.0)
    assert np.allclose(ret, [0.81, 0.9, 1.0], atol=1e-5)
    assert np.allclose(adv, [0.81, 0.9, 1.0], atol=1e-5)


def test_master_adamw_bias_correction_bf16_and_warmup(tmp_path):
    mlx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from research.independent_v2.optim import MasterAdamW

    class DummyBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = type("VT", (), {})()
            self.vision_tower = nn.Module()
            self.vision_tower.merger = nn.Linear(4, 4, bias=False)
            self.vision_tower.merger.weight = self.vision_tower.merger.weight.astype(mlx.bfloat16)

    class DummyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = DummyBase()
            self.head = nn.Linear(4, 4, bias=False)

    net = DummyNet()
    opt = MasterAdamW(
        net,
        lrs=dict(heads=1e-3, lora=1e-4, projector=1e-4),
        weight_decay=0.0,
        projector_warmup_steps=1,
    )
    # Unit gradient everywhere
    grads = dict(
        base=dict(vision_tower=dict(merger=dict(weight=mlx.ones((4, 4), dtype=mlx.bfloat16)))),
        head=dict(weight=mlx.ones((4, 4), dtype=mlx.float32)),
    )
    # Step 1: projector frozen during warmup, head moves by exact 1x lr (NOT 3.16x!)
    s1 = opt.step(net, grads, max_norm=100.0)
    assert s1["delta_projector"] == 0.0
    # 16 elements each moving by 1e-3 -> L2 delta = 4 * 1e-3 = 0.004
    assert np.isclose(s1["delta_heads"], 0.004, rtol=1e-3)

    # Step 2: projector unfreezes and moves cleanly in FP32 master even though stored as BF16
    s2 = opt.step(net, grads, max_norm=100.0)
    assert np.isclose(s2["delta_projector"], 4 * 1e-4, rtol=1e-2)

    # Save & reload preserves step count and master weights
    ckpt = tmp_path / "opt.safetensors"
    opt.save(ckpt)
    opt2 = MasterAdamW(net, lrs=dict(heads=1e-3, lora=1e-4, projector=1e-4), projector_warmup_steps=1)
    opt2.load(ckpt, net)
    assert opt2.step_count == 2


def test_spatial_pointer_decoder_shape_and_grad():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from research.independent_v2.qwen import SpatialPointerDecoder

    dec = SpatialPointerDecoder(hidden_size=32, key_dim=16)
    vis = mx.random.normal((1, 12, 12, 32))

    def loss_fn(m, x):
        keys = m(x)
        return mx.mean(keys * keys)

    val, grads = nn.value_and_grad(dec, loss_fn)(dec, vis)
    mx.eval(val, grads)
    keys = dec(vis)
    mx.eval(keys)
    assert keys.shape == (4096, 16)
    assert np.isfinite(float(val.item()))


def test_continual_learning_metrics_matrix():
    from research.independent_v2.continual import compute_cl_metrics

    # Stage 0 learns task 0 (0.8), transfers +0.1 to task 1 (0.6)
    # Stage 1 learns task 1 (0.9), forgets task 0 down to 0.6, transfers +0.2 to task 2 (0.7)
    # Stage 2 learns task 2 (0.85), task 0 drops to 0.5, task 1 drops to 0.7
    mat = [
        [0.8, 0.6, 0.5],
        [0.6, 0.9, 0.7],
        [0.5, 0.7, 0.85],
    ]
    m = compute_cl_metrics(mat, baseline=0.5)
    assert np.isclose(m["final_avg_score"], (0.5 + 0.7 + 0.85) / 3.0, atol=1e-4)
    assert np.isclose(m["immediate_avg_score"], (0.8 + 0.9 + 0.85) / 3.0, atol=1e-4)
    assert np.isclose(m["backward_transfer"], ((0.5 - 0.8) + (0.7 - 0.9)) / 2.0, atol=1e-4)
    assert np.isclose(m["avg_forgetting"], ((0.8 - 0.5) + (0.9 - 0.7)) / 2.0, atol=1e-4)
    assert np.isclose(m["forward_transfer"], ((0.6 - 0.5) + (0.7 - 0.5)) / 2.0, atol=1e-4)


def test_replay_schedule_equal_budget():
    from research.independent_v2.continual import replay_schedule

    stages = ("waterloo", "austerlitz", "leipzig")
    s0 = replay_schedule(stages, 0, rounds_per_stage=2, games_per_round=3)
    s1 = replay_schedule(stages, 1, rounds_per_stage=2, games_per_round=3)
    s2 = replay_schedule(stages, 2, rounds_per_stage=2, games_per_round=3)
    assert s0 == [["waterloo", "waterloo", "waterloo"], ["waterloo", "waterloo", "waterloo"]]
    assert s1 == [["austerlitz", "austerlitz", "waterloo"], ["austerlitz", "austerlitz", "waterloo"]]
    assert s2 == [["leipzig", "leipzig", "waterloo"], ["leipzig", "leipzig", "austerlitz"]]
    assert sum(len(r) for s in (s0, s1, s2) for r in s) == 18


def test_prior_kl_loss_zero_at_identity_and_buffer_roundtrip(tmp_path):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from research.independent.orders import Pick
    from research.independent_v2.continual import PriorKLBuffer
    from research.independent_v2.train import _prior_kl_loss

    class TinyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind_w = nn.Linear(4, 3, bias=True)
            self.mode_w = nn.Linear(4, 7, bias=True)

        def __call__(self, batch):
            x = batch["x"]
            return dict(
                kind=self.kind_w(x),
                mode=self.mode_w(x),
            )

    net = TinyPolicy()
    batch = dict(x=mx.ones((1, 4), dtype=mx.float32))
    out = net(batch)
    trace = [
        Pick(head="kind", actor=0, valid=(0, 1, 2), choice=1),
        Pick(head="mode", actor=0, valid=(0, 2, 4, 6), choice=2),
    ]
    ref_probs = []
    for p in trace:
        logits = out[p.head][p.actor, mx.array(p.valid)].astype(mx.float32)
        pr = mx.softmax(logits, axis=-1)
        mx.eval(pr)
        ref_probs.append(np.asarray(pr, dtype=np.float32))

    # Zero KL at exact identity
    kl0 = _prior_kl_loss(net, batch, trace, ref_probs)
    mx.eval(kl0)
    assert abs(float(kl0.item())) < 1e-5

    # Perturbed distribution gives strictly positive KL and finite gradients
    perturbed_ref = [np.array([0.8, 0.1, 0.1], dtype=np.float32), np.array([0.7, 0.1, 0.1, 0.1], dtype=np.float32)]
    kl_val, grads = nn.value_and_grad(net, _prior_kl_loss)(net, batch, trace, perturbed_ref)
    mx.eval(kl_val, grads)
    assert float(kl_val.item()) > 1e-3
    from mlx.utils import tree_flatten

    assert all(np.isfinite(np.asarray(g.astype(mx.float32))).all() for _, g in tree_flatten(grads))

    # Buffer balanced sampling + save/load roundtrip
    buf = PriorKLBuffer()
    buf.by_site["waterloo"] = [dict(site="waterloo", id=i) for i in range(10)]
    buf.by_site["austerlitz"] = [dict(site="austerlitz", id=i) for i in range(10)]
    rng = np.random.default_rng(123)
    draw = buf.sample(rng, 4)
    assert len(draw) == 4
    assert sum(1 for d in draw if d["site"] == "waterloo") == 2
    assert sum(1 for d in draw if d["site"] == "austerlitz") == 2
    pkl = tmp_path / "kl_buf.pkl"
    buf.save(pkl)
    buf2 = PriorKLBuffer.load(pkl)
    assert buf2.site_counts() == {"austerlitz": 10, "waterloo": 10}
