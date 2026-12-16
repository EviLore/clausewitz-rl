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


def test_master_adamw_exact_next_update_after_save_resume(tmp_path):
    """Verify save+load of MasterAdamW produces bit-for-bit identical next updates vs uninterrupted run."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from mlx.utils import tree_flatten
    from research.independent_v2.optim import MasterAdamW

    class DummyBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.Module()
            self.vision_tower.merger = nn.Linear(4, 4, bias=False)
            self.vision_tower.merger.weight = self.vision_tower.merger.weight.astype(mx.bfloat16)

    class DummyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = DummyBase()
            self.head = nn.Linear(4, 4, bias=False)

    mx.random.seed(99)
    net_a = DummyNet()
    mx.random.seed(99)
    net_b = DummyNet()
    mx.eval(net_a.parameters(), net_b.parameters())

    opt_a = MasterAdamW(net_a, lrs=dict(heads=3e-4, lora=1e-4, projector=2e-5), projector_warmup_steps=1)
    opt_b = MasterAdamW(net_b, lrs=dict(heads=3e-4, lora=1e-4, projector=2e-5), projector_warmup_steps=1)

    g1 = dict(
        base=dict(vision_tower=dict(merger=dict(weight=mx.full((4, 4), 0.25, dtype=mx.bfloat16)))),
        head=dict(weight=mx.full((4, 4), -0.4, dtype=mx.float32)),
    )
    g2 = dict(
        base=dict(vision_tower=dict(merger=dict(weight=mx.full((4, 4), -0.6, dtype=mx.bfloat16)))),
        head=dict(weight=mx.full((4, 4), 0.7, dtype=mx.float32)),
    )
    g3 = dict(
        base=dict(vision_tower=dict(merger=dict(weight=mx.full((4, 4), 0.15, dtype=mx.bfloat16)))),
        head=dict(weight=mx.full((4, 4), 0.3, dtype=mx.float32)),
    )

    # Run steps 1 & 2 on both
    opt_a.step(net_a, g1)
    opt_a.step(net_a, g2)
    opt_b.step(net_b, g1)
    opt_b.step(net_b, g2)

    # Save opt_b after step 2 and restore into fresh net_c + opt_c
    opt_ckpt = tmp_path / "stage1_opt.safetensors"
    opt_b.save(opt_ckpt)
    mx.random.seed(1234)  # Deliberately different init before load!
    net_c = DummyNet()
    opt_c = MasterAdamW(net_c, lrs=dict(heads=3e-4, lora=1e-4, projector=2e-5), projector_warmup_steps=1)
    opt_c.load(opt_ckpt, net_c)

    # Step 3 must match identically between uninterrupted net_a and resumed net_c!
    stat_a = opt_a.step(net_a, g3)
    stat_c = opt_c.step(net_c, g3)
    assert opt_a.step_count == opt_c.step_count == 3
    assert opt_a.group_steps == opt_c.group_steps
    assert np.isclose(stat_a["delta_heads"], stat_c["delta_heads"], atol=1e-7)
    assert np.isclose(stat_a["delta_projector"], stat_c["delta_projector"], atol=1e-7)
    fa = dict(tree_flatten(net_a.trainable_parameters()))
    fc = dict(tree_flatten(net_c.trainable_parameters()))
    for k in fa:
        assert np.allclose(np.asarray(fa[k].astype(mx.float32)), np.asarray(fc[k].astype(mx.float32)), atol=1e-7)
        assert np.allclose(np.asarray(opt_a.master[k]), np.asarray(opt_c.master[k]), atol=1e-7)


def test_post_acquisition_forgetting_and_factorial_modes():
    from research.independent_v2.continual import CL_MODES, compute_cl_metrics

    assert set(CL_MODES) == {"naive", "prior_kl", "replay_only", "replay_kl"}
    # Arm B scenario: Stage 0 zero-shot Austerlitz=0.875, Stage 1 trained Austerlitz=0.5, Stage 2 final=0.5
    mat = [
        [0.5, 0.875, 0.5],
        [0.5, 0.5, 0.375],
        [0.5, 0.5, 0.75],
    ]
    m = compute_cl_metrics(mat, baseline=0.5)
    assert m["avg_forgetting"] == 0.0
    assert m["avg_forgetting_incl_pretrain"] == 0.1875
    assert m["backward_transfer"] == 0.0


def test_prior_kl_buffer_preserves_distinct_per_episode_terrain(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from research.independent.orders import Pick
    from research.independent_v2.continual import PriorKLBuffer
    import research.independent_v2.qwen as qwen_mod

    class TinyNet(nn.Module):
        def __call__(self, batch):
            val = float(batch["board_tag"])
            return dict(kind=mx.array([[val, 0.0, -val]], dtype=mx.float32))

    monkeypatch.setattr(
        qwen_mod,
        "inputs_v2",
        lambda backend, obs, board, limit: dict(board_tag=int(board[0, 0, 0])),
    )
    b1 = np.full((8, 8, 3), 1, dtype=np.uint8)
    b2 = np.full((8, 8, 3), 2, dtype=np.uint8)
    tr = [Pick(head="kind", actor=0, valid=(0, 1, 2), choice=0)]
    episodes = [
        dict(site="austerlitz", seed=81007, limit=112, board=b1, trajs=[[dict(obs={}, trace=tr)], []]),
        dict(site="austerlitz", seed=81008, limit=112, board=b2, trajs=[[dict(obs={}, trace=tr)], []]),
    ]
    buf = PriorKLBuffer()
    n = buf.capture(None, TinyNet(), episodes, site="austerlitz", per_site=2)
    assert n == 2
    assert len(buf.unique_terrain_hashes("austerlitz")) == 2
    by_seed = {item["seed"]: item for item in buf.by_site["austerlitz"]}
    assert np.array_equal(by_seed[81007]["board"], b1)
    assert np.array_equal(by_seed[81008]["board"], b2)
    assert not np.allclose(by_seed[81007]["ref_probs"][0], by_seed[81008]["ref_probs"][0])


def test_seat_collapse_flags_and_disjoint_panels():
    from research.independent_v2.scenarios import (
        DEV_EVAL_SEEDS,
        GRAND_PPO_TRAIN_START,
        LOCKED_TEST_SEEDS,
        V2_CL_TRAIN_START,
        V2_JOINT_TRAIN_START,
        assert_disjoint_panels,
        seat_collapse_flags,
    )

    assert_disjoint_panels(
        ppo_train=range(GRAND_PPO_TRAIN_START, GRAND_PPO_TRAIN_START + 5000),
        v2_train=range(V2_JOINT_TRAIN_START, V2_JOINT_TRAIN_START + 5000),
        cl_train=range(V2_CL_TRAIN_START, V2_CL_TRAIN_START + 5000),
        dev=DEV_EVAL_SEEDS,
        locked_test=LOCKED_TEST_SEEDS,
    )
    with pytest.raises(ValueError, match="Seed panel overlap"):
        assert_disjoint_panels(a=[1, 2, 3], b=[3, 4, 5])

    # Terminal fixture where ONLY side 1 broke while side 0 remained standing
    terminal_obs = dict(
        strategy=dict(
            armies=[
                dict(name="French", side=0, brokenAt=None),
                dict(name="Anglo", side=1, brokenAt=90),
            ],
            result=dict(sides=[dict(standing=True, score=4), dict(standing=False, score=1)]),
        )
    )
    assert seat_collapse_flags(terminal_obs, 0) == (False, False)
    assert seat_collapse_flags(terminal_obs, 1) == (True, True)


@node
def test_evaluate_v2_controls_and_real_staff_telemetry():
    from research.independent_v2.train import evaluate_v2, paired_difference_summary

    res_stand = evaluate_v2(
        None, None, None, None, ("waterloo",), [82001],
        vs_staff=True, challenger_control="standing_orders", policy_seed=11,
    )
    res_unif = evaluate_v2(
        None, None, None, None, ("waterloo",), [82001],
        vs_staff=True, challenger_control="uniform_factors", policy_seed=11,
    )
    res_tempo = evaluate_v2(
        None, None, None, None, ("waterloo",), [82001],
        vs_staff=True, challenger_control="tempo_matched_random", target_stop_rate=0.05, policy_seed=11,
    )
    # Standing orders issues 0 orders (stop_rate=1.0), whereas staff actually issues real orders (<1.0)!
    s0 = res_stand["by_site"]["waterloo"]["challenger_as_side0"]
    assert s0["challenger_stop_rate"] == 1.0
    assert s0["baseline_stop_rate"] < 1.0
    assert s0["baseline_orders_per_turn"] > 0.0
    assert len(res_stand["per_game_records"]) == 2
    assert res_stand["ci_conditional_on_checkpoint"] is True
    assert res_tempo["by_site"]["waterloo"]["challenger_as_side0"]["challenger_stop_rate"] < 0.25
    diff = paired_difference_summary(res_unif, res_stand)
    assert diff["shared_seeds"] == [82001]
    assert diff["shared_sites"] == ["waterloo"]
