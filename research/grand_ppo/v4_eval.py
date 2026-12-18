"""Unseen holdout (DEV_EVAL_SEEDS[8:16] = 82009-82016), matched controls, and H2H vs v2.1 for Grand ExIt v4.

Evaluates every v4 checkpoint strictly as a zero-search single-forward-pass public neural policy
(zero simulator calls, zero save/restore at test time) and keeps LOCKED_TEST_SEEDS [92001-92016] sealed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .v3_eval import (
    HOLDOUT_SEEDS,
    VAL_SEEDS,
    _load_v3_model,
    _paired_ci,
    _run_matched_control,
    _strip_per_game,
)
from .v3_train import evaluate_h2h_vs_v21, evaluate_vs_staff


def run_v4_eval(
    root: Path = Path("results/grand_ppo_v4"),
    out_path: Path = Path("research/grand_ppo/results_v4.json"),
) -> dict:
    assert_disjoint_panels(
        val_selection=VAL_SEEDS,
        unseen_holdout=HOLDOUT_SEEDS,
        locked_test=LOCKED_TEST_SEEDS,
    )
    t0 = time.monotonic()
    print(f"[v4_eval] Evaluating zero-search v4 checkpoints on unseen {HOLDOUT_SEEDS} (LOCKED_TEST sealed)", flush=True)

    specs = [
        # Track A (#1): Strictly demonstration-free Grand ExIt (zero staff demos, zero scripts)
        ("exit_pure_s42_best", root / "exit_pure_s42" / "best_val.pt", False, (29, 31)),
        ("exit_pure_s137_best", root / "exit_pure_s137" / "best_val.pt", False, (29, 31)),
        ("exit_coord_s42_best", root / "exit_coord_s42" / "best_val.pt", False, (29, 31)),
        ("exit_coord_s42_final", root / "exit_coord_s42" / "final.pt", False, (29,)),
        # Track B (#2): Imitation-bootstrapped ExIt targeting Waterloo France & super-staff
        ("exit_bc_super_iter1", root / "exit_bc_super" / "iter_1.pt", True, (29,)),
        ("exit_bc_super_iter2", root / "exit_bc_super" / "iter_2.pt", True, (29,)),
        ("exit_bc_clean_best", root / "exit_bc_clean" / "best_val.pt", True, (29,)),
    ]

    entries: dict[str, dict] = {}
    raw_stoch: dict[str, list[dict]] = {}
    raw_det: dict[str, list[dict]] = {}
    loaded: dict[str, tuple] = {}

    for name, ckpt, is_imit, ctrl_seeds in specs:
        model, cfg, sha = _load_v3_model(ckpt)
        arm = cfg.get("arm", "waypoint-turn")
        loaded[name] = (model, arm)

        ev_s = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True)
        ev_d = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True)
        raw_stoch[name] = ev_s["per_game"]
        raw_det[name] = ev_d["per_game"]

        ctrl_s = {f"seed_{cs}": _run_matched_control(arm, ev_s["per_game"], HOLDOUT_SEEDS, cs) for cs in ctrl_seeds}
        ctrl_d = {f"seed_{cs}": _run_matched_control(arm, ev_d["per_game"], HOLDOUT_SEEDS, cs) for cs in ctrl_seeds}

        sum_file = ckpt.parent / "summary.json"
        train_meta = {}
        if sum_file.exists():
            sd = json.loads(sum_file.read_text())
            if "cum_searched_games" in sd:
                cum_g = sd["cum_searched_games"]
            elif "wf_seeds" in cfg and "all_seeds" in cfg:
                n_wf = cfg["wf_seeds"][1] - cfg["wf_seeds"][0] + 1
                n_all = cfg["all_seeds"][1] - cfg["all_seeds"][0] + 1
                cum_g = n_wf + n_all * 6
            else:
                cum_g = sd.get("search_wf_games")
            train_meta = {
                "search_mode": cfg.get("search_mode", "evo"),
                "cum_sims": sd.get("cum_sims"),
                "cum_sim_turns": sd.get("cum_sim_turns"),
                "cum_searched_games": cum_g,
                "best_val_iter": sd.get("best_val_iter"),
                "best_val_score": sd.get("best_val_score"),
                "seconds": sd.get("seconds"),
                "search_trajectory": [
                    {
                        "iter": h["iter"],
                        "search_score": h["search_score"],
                        "search_margin": h["search_margin"],
                        "search_waterloo_s0_score": h["search_waterloo_s0_score"],
                        "search_waterloo_s0_margin": h["search_waterloo_s0_margin"],
                        "val_stoch": h["val_stoch"]["score"],
                        "val_det": h["val_det"]["score"],
                        "cum_sims": h["cum_sims"],
                    }
                    for h in sd.get("history", [])
                ],
            }
            if "search_wf_wins" in sd:
                train_meta["search_wf_wins"] = sd["search_wf_wins"]
                train_meta["search_wf_draws"] = sd["search_wf_draws"]
                train_meta["search_wf_games"] = sd["search_wf_games"]
                train_meta["search_other5_score"] = sd["search_other5_score"]

        entries[name] = {
            "arm": arm,
            "is_imitation_control": is_imit,
            "checkpoint": ckpt.name,
            "weights_sha256": sha,
            "params": sum(p.numel() for p in model.parameters()),
            "train_meta": train_meta,
            "holdout_stoch": _strip_per_game(ev_s),
            "holdout_det": _strip_per_game(ev_d),
            "matched_controls_stoch": ctrl_s,
            "matched_controls_det": ctrl_d,
        }
        cs29 = ctrl_s["seed_29"]
        cd29 = ctrl_d["seed_29"]
        print(
            f"  {name:22s} | stoch={ev_s['score']:.4f} (ctrl={cs29['random_score']:.4f}, diff={cs29['score_diff']:+.4f}, m={ev_s['mean_margin']:+.2f}, org={ev_s['lost_org_rate']:.3f}) | "
            f"det={ev_d['score']:.4f} (ctrl={cd29['random_score']:.4f}, diff={cd29['score_diff']:+.4f}, m={ev_d['mean_margin']:+.2f}, org={ev_d['lost_org_rate']:.3f})",
            flush=True,
        )

    v21_ckpt = Path("results/grand_ppo_v21/best_val.pt")
    h2h_vs_v21 = {}
    if v21_ckpt.exists():
        for name in ("exit_pure_s42_best", "exit_pure_s137_best", "exit_coord_s42_best", "exit_bc_super_iter2", "exit_bc_clean_best"):
            model, arm = loaded[name]
            res_s = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=False, deterministic_v21=False)
            res_d = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=True, deterministic_v21=True)
            h2h_vs_v21[name] = {"stoch_vs_stoch": res_s, "det_vs_det": res_d}
            print(
                f"  H2H {name:22s} vs v2.1: stoch={res_s['score']:.4f} ({res_s['mean_margin']:+.2f}) | "
                f"det={res_d['score']:.4f} ({res_d['mean_margin']:+.2f}, org={res_d['lost_org_rate']:.3f})",
                flush=True,
            )

    # Also compute direct paired contrast of our demo-free ExIt models vs v3.1's best pure-RL arm (pure_waypoint_turn_s137_best)
    paired_contrasts = {}
    v31_wp_ckpt = Path("results/grand_ppo_v31/factorial_waypoint_turn_s137/best_val.pt")
    if v31_wp_ckpt.exists():
        v31_m, v31_cfg, _ = _load_v3_model(v31_wp_ckpt)
        v31_s = evaluate_vs_staff(v31_m, v31_cfg["arm"], HOLDOUT_SEEDS, deterministic=False, include_per_game=True)["per_game"]
        v31_d = evaluate_vs_staff(v31_m, v31_cfg["arm"], HOLDOUT_SEEDS, deterministic=True, include_per_game=True)["per_game"]
        for name in ("exit_pure_s42_best", "exit_pure_s137_best", "exit_coord_s42_best"):
            paired_contrasts[f"{name}_det_vs_v31_pure_det"] = _paired_ci(raw_det[name], v31_d, HOLDOUT_SEEDS)
            paired_contrasts[f"{name}_stoch_vs_v31_pure_stoch"] = _paired_ci(raw_stoch[name], v31_s, HOLDOUT_SEEDS)

    archive = {
        "schema": "grand_ppo_v4_exit_results_v1",
        "engine_sha256": engine_sha256(),
        "val_selection_seeds": VAL_SEEDS,
        "unseen_holdout_seeds": HOLDOUT_SEEDS,
        "locked_test_seeds_untouched": True,
        "locked_test_seed_range": [int(LOCKED_TEST_SEEDS[0]), int(LOCKED_TEST_SEEDS[-1])],
        "models_holdout": entries,
        "h2h_vs_v21_holdout": h2h_vs_v21,
        "paired_contrasts_holdout": paired_contrasts,
        "eval_seconds": round(time.monotonic() - t0, 2),
    }
    out_path.write_text(json.dumps(archive, indent=2, allow_nan=False) + "\n")
    print(f"[v4_eval] Wrote {out_path} in {archive['eval_seconds']/60:.1f}m", flush=True)
    return archive


if __name__ == "__main__":
    run_v4_eval()
