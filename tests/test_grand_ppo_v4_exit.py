"""Unit & integration smoke tests for Grand ExIt (v4) search-guided discovery."""

from __future__ import annotations

import copy
import shutil

import pytest

from research.grand_ppo import v3, v3_train, v4_exit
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
