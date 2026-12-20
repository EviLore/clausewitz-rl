"""Unseen holdout (DEV_EVAL_SEEDS[8:16] = 82009-82016), matched controls, and H2H vs v2.1 for Grand PPO v3.1."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from research.independent.evaluate import bootstrap_ci
from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from . import v3, v3_control
from .plans import GrandPlanPolicy, GrandRecurrentPlanPolicy
from .v3_train import evaluate_h2h_vs_v21, evaluate_vs_staff, summarize_records
from .vec_env import VecGrandEnv

VAL_SEEDS = list(DEV_EVAL_SEEDS[:8])
HOLDOUT_SEEDS = list(DEV_EVAL_SEEDS[8:16])


def _strip_per_game(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k != "per_game"}


def _seed_scores(records: list[dict], seeds: list[int]) -> list[float]:
    return [
        float(np.mean([(r["reward"] + 1.0) / 2.0 for r in records if int(r["seed"]) == sd]))
        for sd in seeds
    ]


def _paired_ci(rec_a: list[dict], rec_b: list[dict], seeds: list[int]) -> dict:
    sa = _seed_scores(rec_a, seeds)
    sb = _seed_scores(rec_b, seeds)
    diffs = [a - b for a, b in zip(sa, sb, strict=True)]
    lo, hi = bootstrap_ci(diffs)
    return {
        "mean_a": round(float(np.mean(sa)), 4),
        "mean_b": round(float(np.mean(sb)), 4),
        "diff": round(float(np.mean(diffs)), 4),
        "ci95_seed_clustered": [round(float(lo), 4), round(float(hi), 4)],
        "seeds": seeds,
    }


def _run_fixed_policy(policy_kind: str, seeds: list[int]) -> dict:
    """Evaluate fixed reference ('staff' or 'no_op') vs staff on unseen holdout seeds."""
    records: list[dict] = []
    with VecGrandEnv(len(v3.JOBS)) as vec:
        for sd in seeds:
            encs, _ = vec.reset_all(
                [s for s, _ in v3.JOBS], [sd] * len(v3.JOBS), [p for _, p in v3.JOBS]
            )
            game_recs = [
                {
                    "decisions": 0,
                    "empty_turns": 0,
                    "orders": 0,
                    "targeted": 0,
                    "objectives": 0,
                    "repeats": 0,
                }
                for _ in v3.JOBS
            ]
            live = list(range(len(v3.JOBS)))
            while live:
                act = "staff" if policy_kind == "staff" else []
                futs = {i: vec._pool.submit(vec._step_one, i, act, "staff") for i in live}
                live = []
                for i, fut in futs.items():
                    res = fut.result()
                    issued = vec.slots[i].env.last_issued[vec.slots[i].side]
                    goals = {g["i"] for g in vec.slots[i].obs["goals"]}
                    rec = game_recs[i]
                    rec["decisions"] += 1
                    rec["empty_turns"] += int(not issued)
                    rec["orders"] += len(issued)
                    rec["targeted"] += sum(int(o.get("target", -1)) >= 0 for o in issued)
                    rec["objectives"] += sum(o.get("target") in goals for o in issued)
                    if res["done"]:
                        rec.update(res["info"])
                    else:
                        live.append(i)
            records.extend(game_recs)
    return {
        "policy": policy_kind,
        "engine_sha256": engine_sha256(),
        **summarize_records(records, include_per_game=False),
    }


def _run_matched_control(arm: str, records: list[dict], seeds: list[int], control_seed: int) -> dict:
    pairs = []
    with VecGrandEnv(len(v3.JOBS)) as vec:
        for sd in seeds:
            block = [r for r in records if int(r["seed"]) == sd]
            pairs.extend(v3_control.control_batch(vec, arm, block, control_seed))
    pol_recs = [p["policy"] for p in pairs]
    rnd_recs = [p["random"] for p in pairs]
    rnd_sum = summarize_records(
        [
            {
                **r,
                "decisions": r["turns"],
                "targeted": 0,
                "objectives": 0,
            }
            for r in rnd_recs
        ],
        include_per_game=False,
    )
    paired = _paired_ci(pol_recs, rnd_recs, seeds)
    return {
        "arm": arm,
        "control_seed": int(control_seed),
        "games": len(pairs),
        "identical_traces": int(sum(1 for p in pairs if p["same_trace"])),
        "order_shortfall": int(sum(int(p["order_shortfall"]) for p in pairs)),
        "policy_orders": int(sum(int(p["policy"]["orders"]) for p in pairs)),
        "random_orders": int(sum(int(p["random"]["orders"]) for p in pairs)),
        "policy_score": paired["mean_a"],
        "random_score": paired["mean_b"],
        "score_diff": paired["diff"],
        "score_diff_ci95_seed_clustered": paired["ci95_seed_clustered"],
        "random_mean_margin": rnd_sum["mean_margin"],
        "random_lost_org_rate": rnd_sum["lost_org_rate"],
        "random_by_site": rnd_sum["by_site"],
    }


def _load_v3_model(ckpt_path: Path) -> tuple[GrandPlanPolicy, dict, str]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    is_rec = bool(cfg.get("recurrent")) or ("belief_gru.weight_ih_l0" in blob["model"])
    if is_rec:
        bh = int(cfg.get("belief_hidden") or 64)
        model: GrandPlanPolicy = GrandRecurrentPlanPolicy(width=int(cfg["width"]), belief_hidden=bh).eval()
    else:
        model = GrandPlanPolicy(width=int(cfg["width"])).eval()
    model.load_state_dict(blob["model"])
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    return model, cfg, sha


def run_all(root: Path = Path("results/grand_ppo_v31"), out_path: Path = Path("research/grand_ppo/results_v31.json")) -> dict:
    assert_disjoint_panels(
        val_selection=VAL_SEEDS,
        unseen_holdout=HOLDOUT_SEEDS,
        locked_test=LOCKED_TEST_SEEDS,
    )
    t0 = time.monotonic()
    print(f"[v3_eval] Evaluating unseen holdout seeds {HOLDOUT_SEEDS} (LOCKED_TEST_SEEDS sealed)", flush=True)

    baselines = {
        "staff_vs_staff": _run_fixed_policy("staff", HOLDOUT_SEEDS),
        "no_op_vs_staff": _run_fixed_policy("no_op", HOLDOUT_SEEDS),
    }
    print(
        f"  baselines: staff={baselines['staff_vs_staff']['score']:.4f} "
        f"(lost_org={baselines['staff_vs_staff']['lost_org_rate']:.3f}), "
        f"no_op={baselines['no_op_vs_staff']['score']:.4f} "
        f"(lost_org={baselines['no_op_vs_staff']['lost_org_rate']:.3f})",
        flush=True,
    )

    specs = [
        # Stage 1: Separate imitation warm-start controls (strictly labeled is_imitation_control=True)
        ("bc_only", root / "bc_waypoint_turn" / "bc.pt", True, True, (29, 31)),
        ("bc_kl_ppo_best", root / "bc_kl_ppo_waypoint_turn" / "best_val.pt", True, True, (29, 31)),
        ("bc_kl_ppo_final", root / "bc_kl_ppo_waypoint_turn" / "final.pt", True, True, (29,)),
        ("bc_kl_ppo_v2_best", root / "bc_kl_ppo_v2_waypoint_turn" / "best_val.pt", True, False, (29,)),
        # Stage 2: Demonstration-free 4-arm matched factorial (seed=42, 1,200 campaigns / 2,400 opt steps each)
        ("pure_flat_turn_best", root / "factorial_flat_turn_s42" / "best_val.pt", False, False, (29,)),
        ("pure_flat_turn_final", root / "factorial_flat_turn_s42" / "final.pt", False, False, (29,)),
        ("pure_waypoint_turn_best", root / "factorial_waypoint_turn_s42" / "best_val.pt", False, False, (29,)),
        ("pure_waypoint_turn_final", root / "factorial_waypoint_turn_s42" / "final.pt", False, False, (29,)),
        ("pure_flat_plan_best", root / "factorial_flat_plan_s42" / "best_val.pt", False, False, (29,)),
        ("pure_flat_plan_final", root / "factorial_flat_plan_s42" / "final.pt", False, False, (29,)),
        ("pure_waypoint_plan_best", root / "factorial_waypoint_plan_s42" / "best_val.pt", False, False, (29,)),
        ("pure_waypoint_plan_final", root / "factorial_waypoint_plan_s42" / "final.pt", False, False, (29,)),
        # Stage 2: Second-seed replicate of top demonstration-free arm (waypoint-turn, seed=137)
        ("pure_waypoint_turn_s137_best", root / "factorial_waypoint_turn_s137" / "best_val.pt", False, False, (29,)),
        ("pure_waypoint_turn_s137_final", root / "factorial_waypoint_turn_s137" / "final.pt", False, False, (29,)),
        # Stage 2: Self-play ablation (waypoint-plan with sp=0.50->0.20, 960 games)
        ("pure_sp_waypoint_plan_best", root / "pure_waypoint_plan_s42" / "best_val.pt", False, False, (29,)),
    ]

    entries: dict[str, dict] = {}
    raw_records: dict[str, list[dict]] = {}
    loaded_models: dict[str, tuple[GrandPlanPolicy, str]] = {}

    for name, ckpt, is_imit, run_det, ctrl_seeds in specs:
        model, cfg, sha = _load_v3_model(ckpt)
        arm = cfg["arm"]
        loaded_models[name] = (model, arm)
        ev_stoch = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True)
        raw_records[name] = ev_stoch["per_game"]
        ev_det = (
            _strip_per_game(evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=False))
            if run_det
            else None
        )
        controls = {}
        for cs in ctrl_seeds:
            controls[f"seed_{cs}"] = _run_matched_control(arm, ev_stoch["per_game"], HOLDOUT_SEEDS, cs)

        # Attach training/val summary snippet if present
        sum_file = ckpt.parent / ("bc_summary.json" if ckpt.name == "bc.pt" else "summary.json")
        train_meta = {}
        if sum_file.exists():
            sd = json.loads(sum_file.read_text())
            if ckpt.name == "bc.pt":
                train_meta = {
                    "games": sd["demo_stats"]["games"],
                    "decisions": sd["demo_stats"]["decisions"],
                    "encoding_coverage": sd["demo_stats"]["encoding_coverage"],
                    "val_stoch_score": sd["val_eval_stoch"]["score"],
                    "val_det_score": sd["val_eval_det"]["score"],
                    "seconds": sd["seconds"],
                }
            else:
                train_meta = {
                    "updates": cfg["updates"],
                    "train_games": cfg["updates"] * cfg["seeds_per_update"] * len(v3.JOBS),
                    "seed": cfg["seed"],
                    "train_seed_range": cfg["train_seed_range"],
                    "selected_update": cfg.get("selected_update", cfg["updates"]),
                    "best_val_update": sd["best_val_update"],
                    "best_val_score": sd["best_val_score"],
                    "final_val_score": sd["evaluation"]["score"],
                    "seconds": sd["seconds"],
                }

        c29 = controls["seed_29"]
        entries[name] = {
            "arm": arm,
            "is_imitation_control": is_imit,
            "checkpoint": ckpt.name,
            "weights_sha256": sha,
            "params": sum(p.numel() for p in model.parameters()),
            "train_meta": train_meta,
            "holdout_stoch": _strip_per_game(ev_stoch),
            "holdout_det": ev_det,
            "matched_controls": controls,
        }
        print(
            f"  {name:30s} ({arm:13s}): holdout={ev_stoch['score']:.4f} "
            f"(W={ev_stoch['by_site']['waterloo']['score']:.3f} "
            f"A={ev_stoch['by_site']['austerlitz']['score']:.3f} "
            f"L={ev_stoch['by_site']['leipzig']['score']:.3f}) "
            f"margin={ev_stoch['mean_margin']:+.2f} org={ev_stoch['lost_org_rate']:.3f} "
            f"obj={ev_stoch['objective_hit_rate']:.3f} | "
            f"ctrl29={c29['random_score']:.4f} (diff={c29['score_diff']:+.4f}, "
            f"exact={c29['identical_traces']}/48)",
            flush=True,
        )

    # Direct 48-game H2H matches on unseen holdout 82009-82016 vs Grand PPO v2.1 best_val
    v21_ckpt = Path("results/grand_ppo_v21/best_val.pt")
    h2h_vs_v21 = {}
    if v21_ckpt.exists():
        for name in ("bc_only", "bc_kl_ppo_best", "pure_waypoint_turn_s137_best", "pure_sp_waypoint_plan_best"):
            model, arm = loaded_models[name]
            res = evaluate_h2h_vs_v21(
                model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=False, deterministic_v21=False
            )
            h2h_vs_v21[name] = res
            print(
                f"  H2H {name:28s} vs v2.1: score={res['score']:.4f} "
                f"(W={res['by_site']['waterloo']['score']:.3f} "
                f"A={res['by_site']['austerlitz']['score']:.3f} "
                f"L={res['by_site']['leipzig']['score']:.3f}) "
                f"margin={res['mean_margin']:+.2f} org={res['lost_org_rate']:.3f}",
                flush=True,
            )

    # Seed-clustered paired contrasts across the 8 unseen holdout seeds
    paired_contrasts = {
        "bc_kl_ppo_best_vs_bc_only": _paired_ci(
            raw_records["bc_kl_ppo_best"], raw_records["bc_only"], HOLDOUT_SEEDS
        ),
        "factorial_waypoints_vs_flat_best": _paired_ci(
            raw_records["pure_waypoint_turn_best"] + raw_records["pure_waypoint_plan_best"],
            raw_records["pure_flat_turn_best"] + raw_records["pure_flat_plan_best"],
            HOLDOUT_SEEDS,
        ),
        "factorial_waypoints_vs_flat_final": _paired_ci(
            raw_records["pure_waypoint_turn_final"] + raw_records["pure_waypoint_plan_final"],
            raw_records["pure_flat_turn_final"] + raw_records["pure_flat_plan_final"],
            HOLDOUT_SEEDS,
        ),
        "factorial_persistent_vs_turn_best": _paired_ci(
            raw_records["pure_flat_plan_best"] + raw_records["pure_waypoint_plan_best"],
            raw_records["pure_flat_turn_best"] + raw_records["pure_waypoint_turn_best"],
            HOLDOUT_SEEDS,
        ),
        "factorial_persistent_vs_turn_final": _paired_ci(
            raw_records["pure_flat_plan_final"] + raw_records["pure_waypoint_plan_final"],
            raw_records["pure_flat_turn_final"] + raw_records["pure_waypoint_turn_final"],
            HOLDOUT_SEEDS,
        ),
    }

    archive = {
        "schema": "grand_ppo_v31_results_v1",
        "engine_sha256": engine_sha256(),
        "val_selection_seeds": VAL_SEEDS,
        "unseen_holdout_seeds": HOLDOUT_SEEDS,
        "locked_test_seeds_untouched": True,
        "locked_test_seed_range": [int(LOCKED_TEST_SEEDS[0]), int(LOCKED_TEST_SEEDS[-1])],
        "baselines_holdout": baselines,
        "models_holdout": entries,
        "h2h_vs_v21_holdout": h2h_vs_v21,
        "paired_contrasts_holdout": paired_contrasts,
        "eval_seconds": round(time.monotonic() - t0, 2),
    }
    out_path.write_text(json.dumps(archive, indent=2, allow_nan=False) + "\n")
    print(f"[v3_eval] Wrote {out_path} in {archive['eval_seconds']/60:.1f}m", flush=True)
    return archive


if __name__ == "__main__":
    run_all()
