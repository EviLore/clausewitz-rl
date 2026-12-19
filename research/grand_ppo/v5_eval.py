"""Unseen holdout (DEV_EVAL_SEEDS[8:16] = 82009-82016), matched controls, H2H vs v2.1, and
paired v5 vs v4 / v3.1 contrasts for Grand ExIt v5 (100% demonstration-free Stage A).

Evaluates every v5 checkpoint strictly as a zero-search single-forward-pass public neural policy
(zero simulator calls, zero save/restore at test time) and keeps LOCKED_TEST_SEEDS [92001-92016] sealed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from research.independent_v2.scenarios import (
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


def _extract_v5_train_meta(ckpt: Path) -> dict:
    """Collect exact simulator & RL cost accounting for an ExIt v5 or ExIt+PPO checkpoint."""
    is_ppo = ckpt.parent.name == "ppo_refine"
    exit_dir = ckpt.parent.parent if is_ppo else ckpt.parent
    meta: dict = {"stage": "exit_plus_kl_ppo" if is_ppo else "exit_only"}
    exit_sum_path = exit_dir / "summary.json"
    if exit_sum_path.exists():
        sd = json.loads(exit_sum_path.read_text())
        meta.update(
            {
                "cum_sims": sd.get("cum_sims"),
                "cum_sim_turns": sd.get("cum_sim_turns"),
                "cum_searched_games": sd.get("cum_searched_games"),
                "best_val_iter": sd.get("best_val_iter"),
                "best_val_stoch": sd.get("best_val_stoch"),
                "best_val_det": sd.get("best_val_det"),
                "exit_seconds": sd.get("seconds"),
                "search_trajectory": [
                    {
                        "iter": h["iter"],
                        "searched_games": h["searched_games"],
                        "search_score": h["search_score"],
                        "search_margin": h["search_margin"],
                        "search_by_seat": h.get("search_by_seat"),
                        "early_accepts": h.get("early_accepts"),
                        "buffer_size": h.get("buffer_size"),
                        "val_stoch": h["val_stoch"]["score"],
                        "val_det": h["val_det"]["score"],
                        "cum_sims": h["cum_sims"],
                        "cum_sim_turns": h["cum_sim_turns"],
                    }
                    for h in sd.get("history", [])
                ],
            }
        )
        if is_ppo and sd.get("ppo_refine_summary"):
            meta["ppo_refine"] = sd["ppo_refine_summary"]
    if is_ppo and (ckpt.parent / "summary.json").exists():
        ps = json.loads((ckpt.parent / "summary.json").read_text())
        meta["ppo_seconds"] = ps.get("seconds")
        meta["ppo_best_val_update"] = ps.get("best_val_update")
        meta["ppo_best_val_score"] = ps.get("best_val_score")
        meta["ppo_games"] = int(ps["history"][-1]["episodes_so_far"]) if ps.get("history") else 0
        meta["ppo_decisions"] = int(sum(int(h["train_decisions"]) for h in ps.get("history", [])))
    return meta


def run_v5_eval(
    root: Path = Path("results/grand_ppo_v5"),
    out_path: Path = Path("research/grand_ppo/results_v5.json"),
) -> dict:
    assert_disjoint_panels(
        val_selection=VAL_SEEDS,
        unseen_holdout=HOLDOUT_SEEDS,
        locked_test=LOCKED_TEST_SEEDS,
    )
    t0 = time.monotonic()
    print(f"[v5_eval] Evaluating zero-search demo-free v5 checkpoints on unseen {HOLDOUT_SEEDS} (LOCKED_TEST sealed)", flush=True)

    specs = [
        ("v5_s42_exit_best_stoch", root / "exit_v5_pure_s42" / "best_val_stoch.pt", (29, 31)),
        ("v5_s42_exit_best_det", root / "exit_v5_pure_s42" / "best_val_det.pt", (29,)),
        ("v5_s42_ppo_best", root / "exit_v5_pure_s42" / "ppo_refine" / "best_val.pt", (29, 31)),
        ("v5_s137_exit_best_stoch", root / "exit_v5_pure_s137" / "best_val_stoch.pt", (29, 31)),
        ("v5_s137_exit_best_det", root / "exit_v5_pure_s137" / "best_val_det.pt", (29,)),
        ("v5_s137_ppo_best", root / "exit_v5_pure_s137" / "ppo_refine" / "best_val.pt", (29, 31)),
    ]

    entries: dict[str, dict] = {}
    raw_stoch: dict[str, list[dict]] = {}
    raw_det: dict[str, list[dict]] = {}
    loaded: dict[str, tuple] = {}

    for name, ckpt, ctrl_seeds in specs:
        if not ckpt.exists():
            print(f"  [skip] missing {ckpt}", flush=True)
            continue
        model, cfg, sha = _load_v3_model(ckpt)
        arm = cfg.get("arm", "waypoint-turn")
        loaded[name] = (model, arm)

        ev_s = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True)
        ev_d = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True)
        raw_stoch[name] = ev_s["per_game"]
        raw_det[name] = ev_d["per_game"]

        ctrl_s = {f"seed_{cs}": _run_matched_control(arm, ev_s["per_game"], HOLDOUT_SEEDS, cs) for cs in ctrl_seeds}
        ctrl_d = {f"seed_{cs}": _run_matched_control(arm, ev_d["per_game"], HOLDOUT_SEEDS, cs) for cs in ctrl_seeds}

        entries[name] = {
            "arm": arm,
            "is_imitation_control": False,
            "checkpoint": str(ckpt.relative_to(root)),
            "weights_sha256": sha,
            "params": sum(p.numel() for p in model.parameters()),
            "train_meta": _extract_v5_train_meta(ckpt),
            "holdout_stoch": _strip_per_game(ev_s),
            "holdout_det": _strip_per_game(ev_d),
            "matched_controls_stoch": ctrl_s,
            "matched_controls_det": ctrl_d,
        }
        cs29 = ctrl_s["seed_29"]
        cd29 = ctrl_d["seed_29"]
        print(
            f"  {name:26s} | stoch={ev_s['score']:.4f} (ctrl={cs29['random_score']:.4f}, diff={cs29['score_diff']:+.4f}, m={ev_s['mean_margin']:+.2f}, org={ev_s['lost_org_rate']:.3f}) | "
            f"det={ev_d['score']:.4f} (ctrl={cd29['random_score']:.4f}, diff={cd29['score_diff']:+.4f}, m={ev_d['mean_margin']:+.2f}, org={ev_d['lost_org_rate']:.3f})",
            flush=True,
        )

    v21_ckpt = Path("results/grand_ppo_v21/best_val.pt")
    h2h_vs_v21 = {}
    if v21_ckpt.exists():
        for name in ("v5_s42_exit_best_stoch", "v5_s42_ppo_best", "v5_s137_exit_best_stoch", "v5_s137_ppo_best"):
            if name not in loaded:
                continue
            model, arm = loaded[name]
            res_s = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=False, deterministic_v21=False)
            res_d = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=True, deterministic_v21=True)
            h2h_vs_v21[name] = {"stoch_vs_stoch": res_s, "det_vs_det": res_d}
            print(
                f"  H2H {name:26s} vs v2.1: stoch={res_s['score']:.4f} ({res_s['mean_margin']:+.2f}) | "
                f"det={res_d['score']:.4f} ({res_d['mean_margin']:+.2f}, org={res_d['lost_org_rate']:.3f})",
                flush=True,
            )

    paired_contrasts = {}
    baselines = {
        "v31_pure_s137": Path("results/grand_ppo_v31/factorial_waypoint_turn_s137/best_val.pt"),
        "v4_coord_s42": Path("results/grand_ppo_v4/exit_coord_s42/best_val.pt"),
        "v4_pure_s42": Path("results/grand_ppo_v4/exit_pure_s42/best_val.pt"),
    }
    base_raw: dict[str, tuple[list[dict], list[dict]]] = {}
    for bname, bckpt in baselines.items():
        if bckpt.exists():
            bm, bcfg, _ = _load_v3_model(bckpt)
            barm = bcfg.get("arm", "waypoint-turn")
            bs = evaluate_vs_staff(bm, barm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True)["per_game"]
            bd = evaluate_vs_staff(bm, barm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True)["per_game"]
            base_raw[bname] = (bs, bd)

    for name in ("v5_s42_exit_best_stoch", "v5_s42_ppo_best", "v5_s137_exit_best_stoch", "v5_s137_ppo_best"):
        if name not in raw_stoch:
            continue
        for bname, (bs, bd) in base_raw.items():
            paired_contrasts[f"{name}_stoch_vs_{bname}_stoch"] = _paired_ci(raw_stoch[name], bs, HOLDOUT_SEEDS)
            paired_contrasts[f"{name}_det_vs_{bname}_det"] = _paired_ci(raw_det[name], bd, HOLDOUT_SEEDS)

    # Paired Stage A2 KL-PPO lift over ExIt-only within each seed
    for sd_tag in ("s42", "s137"):
        ex_k = f"v5_{sd_tag}_exit_best_stoch"
        pp_k = f"v5_{sd_tag}_ppo_best"
        if ex_k in raw_stoch and pp_k in raw_stoch:
            paired_contrasts[f"{pp_k}_stoch_vs_{ex_k}_stoch"] = _paired_ci(raw_stoch[pp_k], raw_stoch[ex_k], HOLDOUT_SEEDS)
            paired_contrasts[f"{pp_k}_det_vs_{ex_k}_det"] = _paired_ci(raw_det[pp_k], raw_det[ex_k], HOLDOUT_SEEDS)

    archive = {
        "schema": "grand_ppo_v5_exit_results_v1",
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
    print(f"[v5_eval] Wrote {out_path} in {archive['eval_seconds']/60:.1f}m", flush=True)
    return archive


if __name__ == "__main__":
    run_v5_eval()
