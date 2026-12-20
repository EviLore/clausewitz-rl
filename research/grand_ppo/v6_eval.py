"""Unseen holdout (82009-82016), causal history-scrambling ablations, matched controls,
H2H vs v2.1, and paired contrasts for Grand ExIt v6 (Stage B: Recurrent Temporal Belief).

Keeps LOCKED_TEST_SEEDS [92001-92016] strictly untouched.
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

from .plans import GrandRecurrentPlanPolicy
from .v3_eval import (
    HOLDOUT_SEEDS,
    VAL_SEEDS,
    _load_v3_model,
    _paired_ci,
    _run_matched_control,
)
from .v3_train import evaluate_h2h_vs_v21, evaluate_vs_staff
from .v6_protocol import staff_summary


def _extract_v6_meta(ckpt: Path) -> dict:
    meta: dict = {}
    sp = ckpt.parent / "summary.json"
    if sp.exists():
        sd = json.loads(sp.read_text())
        meta.update(
            {
                "best_val_score": sd.get("best_val_score"),
                "best_val_update": sd.get("best_val_update"),
                "best_val_det_score": sd.get("best_val_det_score"),
                "best_val_det_update": sd.get("best_val_det_update"),
                "ppo_games": int(sd["history"][-1]["episodes_so_far"]) if sd.get("history") else 0,
                "ppo_decisions": int(sum(int(h["train_decisions"]) for h in sd.get("history", []))),
                "seconds": sd.get("seconds"),
            }
        )
    ds = ckpt.parent.parent / "distill_summary.json"
    if ds.exists():
        dd = json.loads(ds.read_text())
        meta["search_meta"] = dd.get("search_meta")
    return meta


def run_v6_eval(
    root: Path = Path("results/grand_ppo_v6"),
    out_path: Path = Path("research/grand_ppo/results_v6.json"),
) -> dict:
    assert_disjoint_panels(
        val_selection=VAL_SEEDS,
        unseen_holdout=HOLDOUT_SEEDS,
        locked_test=LOCKED_TEST_SEEDS,
    )
    t0 = time.monotonic()
    print(f"[v6_eval] Evaluating Stage B recurrent & matched control checkpoints on unseen {HOLDOUT_SEEDS} (LOCKED_TEST sealed)", flush=True)

    # Evaluate stoch-selected best_val.pt AND det-selected best_val_det.pt for each Stage B arm
    specs = [
        # Track A (100% demo-free): 3-arm x 2-seed matched Stage B factorial from v5 ExIt
        ("v6_s42_markov_sharp_best", root / "v6_s42_markov_sharp" / "best_val.pt", False, "intact", (29, 31)),
        ("v6_s42_markov_sharp_det", root / "v6_s42_markov_sharp" / "best_val_det.pt", False, "intact", (29,)),
        ("v6_s42_current_only_best", root / "v6_s42_current_only" / "best_val.pt", False, "current_only", (29, 31)),
        ("v6_s42_current_only_det", root / "v6_s42_current_only" / "best_val_det.pt", False, "current_only", (29,)),
        ("v6_s42_recurrent_best", root / "v6_s42_recurrent" / "best_val.pt", False, "intact", (29, 31)),
        ("v6_s42_recurrent_det", root / "v6_s42_recurrent" / "best_val_det.pt", False, "intact", (29, 31)),
        ("v6_s137_markov_sharp_best", root / "v6_s137_markov_sharp" / "best_val.pt", False, "intact", (29, 31)),
        ("v6_s137_markov_sharp_det", root / "v6_s137_markov_sharp" / "best_val_det.pt", False, "intact", (29,)),
        ("v6_s137_current_only_best", root / "v6_s137_current_only" / "best_val.pt", False, "current_only", (29, 31)),
        ("v6_s137_current_only_det", root / "v6_s137_current_only" / "best_val_det.pt", False, "current_only", (29,)),
        ("v6_s137_recurrent_best", root / "v6_s137_recurrent" / "best_val.pt", False, "intact", (29, 31)),
        ("v6_s137_recurrent_det", root / "v6_s137_recurrent" / "best_val_det.pt", False, "intact", (29, 31)),
        # Track B (strictly labeled imitation control): targeted Waterloo France recurrent vs current_only
        ("v6_wf_recurrent_dist", root / "v6_wf_recurrent" / "distilled.pt", True, "intact", (29,)),
        ("v6_wf_current_only_dist", root / "v6_wf_current_only" / "distilled.pt", True, "current_only", (29,)),
        ("v6_wf_recurrent_ppo_best", root / "v6_wf_recurrent" / "ppo_refine" / "best_val.pt", True, "intact", (29, 31)),
        ("v6_wf_recurrent_ppo_det", root / "v6_wf_recurrent" / "ppo_refine" / "best_val_det.pt", True, "intact", (29, 31)),
        ("v6_wf_current_only_ppo_best", root / "v6_wf_current_only" / "ppo_refine" / "best_val.pt", True, "current_only", (29,)),
        ("v6_wf_current_only_ppo_det", root / "v6_wf_current_only" / "ppo_refine" / "best_val_det.pt", True, "current_only", (29,)),
    ]

    entries: dict[str, dict] = {}
    raw_stoch: dict[str, list[dict]] = {}
    raw_det: dict[str, list[dict]] = {}
    loaded: dict[str, tuple] = {}
    eval_cache: dict[tuple[str, str], tuple[dict, dict]] = {}

    for name, ckpt, is_imit, b_mode, ctrl_seeds in specs:
        if not ckpt.exists():
            print(f"  [skip] missing {ckpt}", flush=True)
            continue
        model, cfg, sha = _load_v3_model(ckpt)
        arm = cfg.get("arm", "waypoint-turn")
        loaded[name] = (model, arm, b_mode)

        cache_key = (sha, b_mode)
        if cache_key in eval_cache:
            ev_s, ev_d = eval_cache[cache_key]
        else:
            ev_s = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True, belief_mode=b_mode)
            ev_d = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True, belief_mode=b_mode)
            eval_cache[cache_key] = (ev_s, ev_d)
        raw_stoch[name] = ev_s["per_game"]
        raw_det[name] = ev_d["per_game"]

        ctrl_s = {f"seed_{cs}": _run_matched_control(arm, ev_s["per_game"], HOLDOUT_SEEDS, cs) for cs in ctrl_seeds}
        ctrl_d = {f"seed_{cs}": _run_matched_control(arm, ev_d["per_game"], HOLDOUT_SEEDS, cs) for cs in ctrl_seeds}

        belief_norms = None
        if isinstance(model, GrandRecurrentPlanPolicy):
            belief_norms = {
                "belief_to_ctx_l2": round(float(model.belief_to_ctx.weight.detach().norm().item()), 4),
                "belief_to_corps_l2": round(float(model.belief_to_corps.weight.detach().norm().item()), 4),
            }

        entries[name] = {
            "arm": arm,
            "is_imitation_control": is_imit,
            "recurrent": isinstance(model, GrandRecurrentPlanPolicy),
            "belief_mode_eval": b_mode,
            "belief_weight_norms": belief_norms,
            "checkpoint": str(ckpt.relative_to(root)),
            "weights_sha256": sha,
            "params": sum(p.numel() for p in model.parameters()),
            "train_meta": _extract_v6_meta(ckpt),
            "holdout_stoch": staff_summary(ev_s),
            "holdout_det": staff_summary(ev_d),
            "matched_controls_stoch": ctrl_s,
            "matched_controls_det": ctrl_d,
        }
        cs29 = ctrl_s["seed_29"]
        cd29 = ctrl_d["seed_29"]
        ws0_d = ev_d["by_site"]["waterloo"]["side_0"]["score"]
        print(
            f"  {name:28s} | st={ev_s['score']:.4f} (diff={cs29['score_diff']:+.4f}, m={ev_s['mean_margin']:+.2f}, org={ev_s['lost_org_rate']:.2f}) | "
            f"dt={ev_d['score']:.4f} (diff={cd29['score_diff']:+.4f}, m={ev_d['mean_margin']:+.2f}, org={ev_d['lost_org_rate']:.2f}, W_s0={ws0_d:.2f})",
            flush=True,
        )

    # Causal history-scrambling & current_only ablations on every trained recurrent model (same weights!)
    scramble_ablations: dict[str, dict] = {}
    for name in (
        "v6_s42_recurrent_best",
        "v6_s42_recurrent_det",
        "v6_s137_recurrent_best",
        "v6_s137_recurrent_det",
        "v6_wf_recurrent_ppo_best",
        "v6_wf_recurrent_ppo_det",
    ):
        if name not in loaded:
            continue
        model, arm, _bm = loaded[name]
        if not isinstance(model, GrandRecurrentPlanPolicy):
            continue
        ev_scr_s = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True, belief_mode="scrambled_past")
        ev_scr_d = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True, belief_mode="scrambled_past")
        ev_cur_s = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True, belief_mode="current_only")
        ev_cur_d = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True, belief_mode="current_only")
        scramble_ablations[name] = {
            "scrambled_past_stoch": staff_summary(ev_scr_s),
            "scrambled_past_det": staff_summary(ev_scr_d),
            "current_only_stoch": staff_summary(ev_cur_s),
            "current_only_det": staff_summary(ev_cur_d),
            "intact_minus_scrambled_stoch": _paired_ci(raw_stoch[name], ev_scr_s["per_game"], HOLDOUT_SEEDS),
            "intact_minus_scrambled_det": _paired_ci(raw_det[name], ev_scr_d["per_game"], HOLDOUT_SEEDS),
            "intact_minus_current_only_stoch": _paired_ci(raw_stoch[name], ev_cur_s["per_game"], HOLDOUT_SEEDS),
            "intact_minus_current_only_det": _paired_ci(raw_det[name], ev_cur_d["per_game"], HOLDOUT_SEEDS),
        }
        ds = scramble_ablations[name]["intact_minus_scrambled_det"]
        dc = scramble_ablations[name]["intact_minus_current_only_det"]
        print(
            f"  SCRAMBLE {name:24s} det: intact={ds['mean_a']:.4f} vs scr={ds['mean_b']:.4f} (diff={ds['diff']:+.4f} {ds['ci95_seed_clustered']}) "
            f"| vs cur={dc['mean_b']:.4f} (diff={dc['diff']:+.4f} {dc['ci95_seed_clustered']})",
            flush=True,
        )

    # Direct paired contrasts between matched Stage B arms (recurrent vs current_only vs markov_sharp)
    paired_contrasts: dict[str, dict] = {}
    for sd in ("s42", "s137"):
        for suf in ("best", "det"):
            rec_k = f"v6_{sd}_recurrent_{suf}"
            cur_k = f"v6_{sd}_current_only_{suf}"
            mk_k = f"v6_{sd}_markov_sharp_{suf}"
            if rec_k in raw_det and cur_k in raw_det:
                paired_contrasts[f"{rec_k}_vs_{cur_k}_det"] = _paired_ci(raw_det[rec_k], raw_det[cur_k], HOLDOUT_SEEDS)
                paired_contrasts[f"{rec_k}_vs_{cur_k}_stoch"] = _paired_ci(raw_stoch[rec_k], raw_stoch[cur_k], HOLDOUT_SEEDS)
            if rec_k in raw_det and mk_k in raw_det:
                paired_contrasts[f"{rec_k}_vs_{mk_k}_det"] = _paired_ci(raw_det[rec_k], raw_det[mk_k], HOLDOUT_SEEDS)
                paired_contrasts[f"{rec_k}_vs_{mk_k}_stoch"] = _paired_ci(raw_stoch[rec_k], raw_stoch[mk_k], HOLDOUT_SEEDS)

    for suf in ("ppo_best", "ppo_det"):
        r_k = f"v6_wf_recurrent_{suf}"
        c_k = f"v6_wf_current_only_{suf}"
        if r_k in raw_det and c_k in raw_det:
            paired_contrasts[f"{r_k}_vs_{c_k}_det"] = _paired_ci(raw_det[r_k], raw_det[c_k], HOLDOUT_SEEDS)
            paired_contrasts[f"{r_k}_vs_{c_k}_stoch"] = _paired_ci(raw_stoch[r_k], raw_stoch[c_k], HOLDOUT_SEEDS)

    # H2H vs 4x larger Grand PPO v2.1 for top Stage B models
    v21_ckpt = Path("results/grand_ppo_v21/best_val.pt")
    h2h_vs_v21 = {}
    if v21_ckpt.exists():
        for name in (
            "v6_s42_recurrent_best",
            "v6_s42_markov_sharp_best",
            "v6_s137_recurrent_best",
            "v6_wf_recurrent_ppo_best",
            "v6_wf_current_only_ppo_det",
        ):
            if name not in loaded:
                continue
            model, arm, b_mode = loaded[name]
            res_s = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=False, deterministic_v21=False, belief_mode=b_mode)
            res_d = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=True, deterministic_v21=True, belief_mode=b_mode)
            h2h_vs_v21[name] = {"stoch_vs_stoch": res_s, "det_vs_det": res_d}
            print(
                f"  H2H {name:26s} vs v2.1: stoch={res_s['score']:.4f} ({res_s['mean_margin']:+.2f}) | "
                f"det={res_d['score']:.4f} ({res_d['mean_margin']:+.2f}, org={res_d['lost_org_rate']:.3f})",
                flush=True,
            )

    archive = {
        "schema": "grand_ppo_v6_belief_results_v1",
        "engine_sha256": engine_sha256(),
        "val_selection_seeds": VAL_SEEDS,
        "unseen_holdout_seeds": HOLDOUT_SEEDS,
        "locked_test_seeds_untouched": True,
        "locked_test_seed_range": [int(LOCKED_TEST_SEEDS[0]), int(LOCKED_TEST_SEEDS[-1])],
        "models_holdout": entries,
        "scramble_ablations_holdout": scramble_ablations,
        "paired_contrasts_holdout": paired_contrasts,
        "h2h_vs_v21_holdout": h2h_vs_v21,
        "eval_seconds": round(time.monotonic() - t0, 2),
    }
    out_path.write_text(json.dumps(archive, indent=2, allow_nan=False) + "\n")
    print(f"[v6_eval] Wrote {out_path} in {archive['eval_seconds']/60:.1f}m", flush=True)
    return archive


if __name__ == "__main__":
    run_v6_eval()
