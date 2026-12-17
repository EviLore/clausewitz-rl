"""Public-history, action replay and semi-Markov credit checks for Grand PPO v3."""

import shutil
from copy import deepcopy

import numpy as np
import pytest
import torch

from research.grand_ppo import v3, v3_control
from research.grand_ppo.plans import (
    DURATIONS,
    MAX_WAYPOINTS,
    ORDER_DIM,
    GrandPlanPolicy,
    PlanMemory,
    batch_states,
    decision_state,
    destination_mask,
)
from research.grand_ppo.vec_env import VecGrandEnv
from research.independent_v2.scenarios import LOCKED_TEST_SEEDS

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


@pytest.fixture(scope="module")
def board():
    with VecGrandEnv(1) as vec:
        enc, _ = vec.reset_one(0, "waterloo", 100001, 0)
        return vec.slots[0].obs, enc


@node
def test_public_corps_bindings_turn_history_and_interrupts(board):
    obs, enc = board
    first = PlanMemory()
    before = first.observe(obs, enc)
    first.review_at = 6
    obs = deepcopy(obs)
    obs["turn"] = 2
    cid = next(iter(enc["corps"]))
    c = obs["corps"][cid]
    c["pending"] = {"mode": "press", "target": 301, "at": 3}
    obs["units"][0]["fatigue"] += 5
    second = first.observe(obs, enc)
    assert first.review_at == 6 and first.interrupts == 0
    assert second[cid, ORDER_DIM + obs["modes"].index("press")] == 1
    assert second[cid, 2 * ORDER_DIM] == pytest.approx(1 / 20)
    assert second[cid, 2 * ORDER_DIM + 1] == pytest.approx(1 / 9)
    assert (second[:, 2 * ORDER_DIM + 4] > 0).any()
    assert not before[:, ORDER_DIM : 2 * ORDER_DIM].any()

    obs["turn"] = 3
    obs["goals"][0]["owner"] = 1 - obs["goals"][0]["owner"]
    c["order"], c["pending"] = c["pending"], None
    third = first.observe(obs, enc)
    assert third[cid, 2 * ORDER_DIM] == 0
    assert not third[cid, ORDER_DIM : 2 * ORDER_DIM].any()
    assert first.review_at == 3 and first.interrupts == 1
    first.review_at = 9
    obs["turn"] = 4
    obs["strategy"]["armies"][0]["status"] = "critical"
    first.observe(obs, enc)
    assert (first.review_at, first.interrupts) == (4, 2)


@node
def test_plan_inputs_ignore_private_hints_and_restrict_routes(board):
    obs, enc = board
    altered = deepcopy(obs)
    for c in altered["corps"]:
        c.update(goal=-1, name="irrelevant", role="irrelevant")
    altered.update(seed=1, winner=0)
    altered["strategy"]["result"] = {"private": True}
    versions = [
        decision_state(o, enc, PlanMemory().observe(o, enc), True)
        for o in (obs, altered)
    ]
    for k in versions[0]:
        np.testing.assert_array_equal(versions[0][k], versions[1][k])
    restricted = versions[0]["destinations"]
    raw = destination_mask(obs, enc, False)
    assert not np.any(restricted & ~raw)
    for i, c in enc["corps"].items():
        assert 1 <= restricted[i].sum() <= MAX_WAYPOINTS < raw[i].sum()
        assert restricted[i, c["pos"]]
        assert all(restricted[i, g["i"]] for g in obs["goals"] if raw[i, g["i"]])

    altered["strategy"]["victory"]["observations"] = [
        {"supported": [True, False, False, False, False]}
    ]
    support = decision_state(altered, enc, versions[0]["history"], True)["support"]
    assert support[obs["goals"][0]["i"]] == pytest.approx(1 / 6)


@node
@pytest.mark.parametrize("arm", v3.ARMS)
def test_joint_likelihood_replay_masks_stop_and_unused_targets(arm, board):
    obs, enc = board
    state = decision_state(
        obs, enc, PlanMemory().observe(obs, enc), arm.startswith("waypoint-")
    )
    x = batch_states([state, state], "cpu")
    model = GrandPlanPolicy(width=8)
    persistent = arm.endswith("-plan")

    # First row issues a Press, then an untargeted Hold and then STOP.
    # Second row stops immediately. Decoder draws after STOP must have zero weight.
    def scripted(logits, k, factor):
        if factor == 0:
            if k == 1:
                assert logits[0, 1] < -1e8  # actor without replacement
            return torch.tensor([[1, 2, 0, 0][k], 0])
        if factor == 1:
            return torch.tensor([obs["modes"].index("press" if k == 0 else "hold"), 0])
        if factor == 2:
            return logits.argmax(-1)
        return torch.tensor([2, 1])

    with torch.no_grad():
        sampled = model(x, persistent, sample=scripted)
    actions = sampled["actions"].clone()
    assert not actions[1, :-1].any() and not actions[0, 5:-1].any()
    assert state["destinations"][0, actions[0, 2]]
    assert actions[:, -1].tolist() == ([2, 1] if persistent else [0, 0])
    actions[1, 1:-1] = 1
    actions[0, 5] = 3
    replay = model(x, persistent, actions=actions)
    for key in ("logp", "entropy", "value"):
        torch.testing.assert_close(replay[key], sampled[key])
    sum(replay[k].mean() for k in ("logp", "value", "collapse", "margin")).backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
    assert model.target_query.weight.grad.abs().sum() > 0
    assert (model.duration_head.weight.grad is not None) == persistent


def test_credit_discounts_terminal_turn_and_telescopes_shaping():
    # First choice ends after three turns and second ends after two.
    steps = [
        {"turn": 1, "phi": 0.5, "value": 0.1},
        {"turn": 4, "phi": -0.5, "value": 0.2},
    ]
    result = {"turns": 5, "reward": 1, "side": 0, "margin": 2, "collapsed": False}
    v3.finish_episode(steps, result, gamma=0.9, lam=1.0, pbrs=0.25)
    assert steps[0]["ret"] == pytest.approx(0.9**4 - 0.125)
    assert steps[1]["ret"] == pytest.approx(0.9 + 0.125)
    assert steps[0]["advantage"] == pytest.approx(steps[0]["ret"] - 0.1)


def test_panels_fail_before_simulation(tmp_path):
    for flag in (True, False):
        with pytest.raises(ValueError, match="pool"):
            v3.play_batch(None, None, "flat-turn", LOCKED_TEST_SEEDS[0], training=flag)
    with pytest.raises(ValueError, match="pool"):
        v3.train(tmp_path, "flat-turn", train_start=114999, updates=2)
    with pytest.raises(ValueError, match="development"):
        v3.train(tmp_path, "flat-turn", eval_seeds=17)


@node
def test_train_and_reload_real_two_seat_games(tmp_path, monkeypatch):
    # Bound the integration run to one map. Exercise real engine episodes and updates.
    monkeypatch.setattr(v3, "JOBS", (("waterloo", 0), ("waterloo", 1)))
    summary = v3.train(tmp_path, "waypoint-plan", epochs=1, width=8)
    history = summary["history"][0]
    assert history["optimizer_steps"] == 12 and np.isfinite(history["mean_loss"])
    assert history["decisions"] < history["turns"]
    for r in history["per_game"]:
        assert r["seed"] == 100001
        assert sum(r["review_intervals"]) == r["decisions"]
        assert r["orders"] <= 4 * r["decisions"]
        assert r["turns"] - r["empty_turns"] <= r["decisions"]
    ckpt = torch.load(tmp_path / "final.pt", map_location="cpu", weights_only=True)
    assert ckpt["config"]["intervals"] == list(DURATIONS)
    torch.manual_seed(42)
    model = GrandPlanPolicy(width=8)
    assert not torch.equal(
        model.duration_head.weight, ckpt["model"]["duration_head.weight"]
    )
    model.load_state_dict(ckpt["model"])
    with VecGrandEnv(2) as vec:
        paths, records = v3.play_batch(
            vec, model, "waypoint-plan", 82001, training=False
        )
    assert paths == [] and records == summary["evaluation"]["per_game"]

    # New traces should be directly usable, even without a checkpoint file.
    (tmp_path / "final.pt").unlink()
    controls = v3_control.evaluate(tmp_path, "waypoint-plan")
    assert not controls["replayed_policy"]
    assert controls["policy_score"] == summary["evaluation"]["score"]
    for pair in controls["pairs"]:
        p, r = pair["policy"], pair["random"]
        v3_control.verify_trace(p)
        v3_control.verify_trace(r)
        assert pair["order_shortfall"] == p["orders"] - r["orders"] >= 0
        assert all(
            n <= (p["order_counts"][t] if t < p["turns"] else 0)
            for t, n in enumerate(r["order_counts"])
        )


@node
def test_random_control_obeys_counts_masks_and_available_corps(board):
    obs, enc = board

    def pick(enc):
        return v3_control.random_orders(obs, enc, 4, True, np.random.default_rng(11))

    sampled = pick(enc)
    assert sampled == pick(enc) and len({o["c"] for o in sampled}) == 4
    legal = destination_mask(obs, enc, True)
    ids = {c["corps_id"]: i for i, c in enc["corps"].items()}
    for order in sampled:
        if "target" in order:
            assert legal[ids[order["c"]], order["target"]]
    limited = {**enc, "corps": dict(list(enc["corps"].items())[:2])}
    assert len(pick(limited)) == 2
    assert pick({**enc, "corps": {}}) == []


def test_control_rejects_broken_counts_and_reserved_seeds():
    with pytest.raises(ValueError, match="trace"):
        v3_control.verify_trace(
            {"turns": 1, "order_counts": [5], "orders": 5, "empty_turns": 0}
        )
    with pytest.raises(ValueError, match="pool"):
        v3_control.control_batch(
            None, "flat-turn", [{"seed": LOCKED_TEST_SEEDS[0]}], 29
        )


def test_archived_v3_pilot_counts_and_pairing():
    import json
    from pathlib import Path

    archive = Path(v3.__file__).with_name("results_v3_pilot.json")
    runs = json.loads(archive.read_text())
    assert set(runs) == set(v3.ARMS)
    for arm, run in runs.items():
        assert run["config"]["arm"] == arm
        assert run["config"]["seed"] == 42
        assert [h["optimizer_steps"] for h in run["training"]] == [24] * 4
        for seed, update in enumerate(run["training"], 110001):
            assert [(r["site"], r["side"], r["seed"]) for r in update["per_game"]] == [
                (*job, seed) for job in v3.JOBS
            ]
        ev = run["evaluation"]
        assert ev["weights_sha256"] == run["weights_sha256"]
        assert ev["games"] == len(ev["pairs"]) == 24
        for name in ("policy", "random"):
            records = [p[name] for p in ev["pairs"]]
            assert [(r["site"], r["side"], r["seed"]) for r in records] == [
                (*job, seed) for seed in range(82001, 82005) for job in v3.JOBS
            ]
            for record in records:
                v3_control.verify_trace(record)
            assert ev[name + "_score"] == pytest.approx(
                np.mean([(r["reward"] + 1) / 2 for r in records])
            )
        assert ev["identical_traces"] == sum(
            p["policy"]["order_counts"] == p["random"]["order_counts"]
            for p in ev["pairs"]
        )
        assert ev["order_shortfall"] == sum(
            p["policy"]["orders"] - p["random"]["orders"] for p in ev["pairs"]
        )
