"""Unit & smoke tests for Grand ExIt v8 (procedural 64x64 worker, multi-theater PPO, & WF rhythmic search)."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
import torch

from research.grand_ppo import v3, v3_train, v8_eval
from research.grand_ppo.plans import GrandRecurrentPlanPolicy
from research.grand_ppo.v8_proc import (
    PROC_TRAIN_SITES,
    PROC_VAL_SITES,
    ProcVecGrandEnv,
    assert_disjoint_proc_theaters,
    evaluate_vs_staff_sites,
)
from research.grand_ppo.v8_scale import (
    RhythmicMacroSchedule,
    eval_schedules_parallel,
    harvest_schedule_trajectories,
    mutate_schedule,
    random_schedule,
)
from research.grand_ppo.vec_env import VecGrandEnv

node = pytest.mark.skipif(not shutil.which("node"), reason="GrandEnv needs Node")


def test_proc_theater_splits_are_disjoint():
    assert_disjoint_proc_theaters()
    assert len(PROC_TRAIN_SITES) == 16
    assert len(PROC_VAL_SITES) == 4


@node
def test_proc_vec_grand_env_runs_procedural_and_historical_sites():
    pol = GrandRecurrentPlanPolicy(width=8, belief_hidden=16).eval()
    with ProcVecGrandEnv(4) as vec:
        ev = evaluate_vs_staff_sites(
            pol,
            "waypoint-turn",
            (PROC_TRAIN_SITES[0], PROC_VAL_SITES[0]),
            [82001],
            deterministic=True,
            vec=vec,
        )
    assert ev["games"] == 4
    assert PROC_TRAIN_SITES[0] in ev["by_site"]
    assert PROC_VAL_SITES[0] in ev["by_site"]


@node
def test_rhythmic_schedule_search_and_trajectory_harvest():
    rng = np.random.default_rng(42)
    s0 = random_schedule(rng, n_goals=4)
    s1 = mutate_schedule(s0, rng, n_goals=4)
    assert isinstance(s1, RhythmicMacroSchedule)
    with VecGrandEnv(2) as vec:
        sums, sims, turns = eval_schedules_parallel(vec, [s0, s1], [114501], site="waterloo", side=0)
        assert len(sums) == 2 and sims == 2 and turns > 20
        ex, meta = harvest_schedule_trajectories(vec, s0, [114501], site="waterloo", side=0)
        assert meta["games"] == 1
        assert isinstance(ex, list)


@node
def test_multitheater_train_v31_smoke_saves_best_combined(tmp_path, monkeypatch):
    monkeypatch.setattr(v3_train, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))
    monkeypatch.setattr(v3, "JOBS", (("austerlitz", 0), ("austerlitz", 1)))
    init_p = tmp_path / "rec_init.pt"
    pol = GrandRecurrentPlanPolicy(width=8, belief_hidden=16)
    torch.save(
        {"config": {"width": 8, "arm": "waypoint-turn", "recurrent": True, "belief_hidden": 16}, "model": pol.state_dict()},
        init_p,
    )

    def sampler(u, u_seeds, rng):
        return [("austerlitz", u_seeds[0], 0), (PROC_TRAIN_SITES[0], u_seeds[0], 1)]

    out = tmp_path / "v8_multi_smoke"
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
        train_start=114101,
        device="cpu",
        init_ckpt=init_p,
        kl_coef_start=0.05,
        kl_coef_end=0.02,
        ent_coef=0.0,
        recurrent=True,
        belief_hidden=16,
        belief_mode="intact",
        job_sampler=sampler,
        vec_factory=ProcVecGrandEnv,
        proc_val_sites=(PROC_VAL_SITES[0],),
        proc_val_seeds=(82001,),
    )
    assert summary["best_combined_score"] is not None
    assert (out / "best_combined.pt").exists()


def test_v8_eval_paired_ci_sites():
    rows_a = [
        {"site": "proc_a", "seed": 1, "side": 0, "reward": 1.0},
        {"site": "proc_a", "seed": 1, "side": 1, "reward": 1.0},
        {"site": "proc_b", "seed": 1, "side": 0, "reward": 0.0},
        {"site": "proc_b", "seed": 1, "side": 1, "reward": 1.0},
    ]
    rows_b = [
        {"site": "proc_a", "seed": 1, "side": 0, "reward": -1.0},
        {"site": "proc_a", "seed": 1, "side": 1, "reward": -1.0},
        {"site": "proc_b", "seed": 1, "side": 0, "reward": -1.0},
        {"site": "proc_b", "seed": 1, "side": 1, "reward": -1.0},
    ]
    ci = v8_eval._paired_ci_sites(rows_a, rows_b)
    assert ci["n_games"] == 4 and ci["n_theaters"] == 2
    assert ci["mean_a"] == 0.875 and ci["mean_b"] == 0.0
    assert ci["ci95_theater_clustered"][0] > 0.5
