"""Comprehensive evaluation for Grand ExIt v8 (Stage D):
  - Historical unseen holdout (82009-82016) vs. stationary `staff` (48g, stoch & det, matched controls,
    exact Waterloo France activity & win rate, H2H vs. 4x larger v2.1)
  - Strictly disjoint unseen procedural benchmark theaters (`7100..7499` from Clausewitz proc-dev-v1,
    32g/model on seeds 91003-91004, stoch & det, with direct paired bootstrap contrasts vs. v7 & v6)
  - Unseen-pivot (T29) non-stationary deceptive suite (192g) for top Stage D models

Keeps LOCKED_TEST_SEEDS [92001-92016] strictly untouched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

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
from .v7_eval import UNSEEN_PIVOT_TURN, evaluate_vs_nonstationary
from .v8_proc import (
    PROC_BENCH_DEV_SITES,
    PROC_TRAIN_SITES,
    PROC_VAL_SITES,
    ProcVecGrandEnv,
    assert_disjoint_proc_theaters,
    evaluate_vs_staff_sites,
)
from .v8_scale import RhythmicMacroSchedule, eval_schedules_parallel

PROC_EVAL_SEEDS = [82009, 82010]


def _extract_v8_meta(ckpt: Path) -> dict:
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
                "best_combined_score": sd.get("best_combined_score"),
                "best_combined_update": sd.get("best_combined_update"),
                "ppo_games": int(sd["history"][-1]["episodes_so_far"]) if sd.get("history") else 0,
                "seconds": sd.get("seconds"),
            }
        )
    ds = ckpt.parent.parent / "distill_summary.json"
    if ds.exists():
        dd = json.loads(ds.read_text())
        if "search_meta" in dd:
            meta["search_meta"] = dd["search_meta"]
        if "discovery_meta" in dd:
            meta["discovery_meta"] = {
                k: v for k, v in dd["discovery_meta"].items() if k != "gen_logs"
            }
    return meta


def _paired_ci_sites(rows_a: list[dict], rows_b: list[dict], n_boot: int = 2000) -> dict:
    """Cluster paired bootstrap by procedural theater (`site`) across all (site, seed, side) games."""
    sites = sorted({r["site"] for r in rows_a})
    by_site_a = {s: [] for s in sites}
    by_site_b = {s: [] for s in sites}
    for ra, rb in zip(rows_a, rows_b, strict=True):
        assert (ra["site"], ra["seed"], ra["side"]) == (rb["site"], rb["seed"], rb["side"])
        by_site_a[ra["site"]].append((float(ra["reward"]) + 1.0) / 2.0)
        by_site_b[rb["site"]].append((float(rb["reward"]) + 1.0) / 2.0)
    diffs = np.array([np.mean(by_site_a[s]) - np.mean(by_site_b[s]) for s in sites], dtype=np.float64)
    rng = np.random.default_rng(12345)
    idx = rng.integers(0, len(sites), size=(n_boot, len(sites)))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    ma = float(np.mean([(float(r["reward"]) + 1.0) / 2.0 for r in rows_a]))
    mb = float(np.mean([(float(r["reward"]) + 1.0) / 2.0 for r in rows_b]))
    return {
        "n_games": len(rows_a),
        "n_theaters": len(sites),
        "mean_a": round(ma, 4),
        "mean_b": round(mb, 4),
        "diff": round(ma - mb, 4),
        "ci95_theater_clustered": [round(float(lo), 4), round(float(hi), 4)],
    }


def _strip_per_game(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "per_game"}


def run_v8_eval(
    root: Path = Path("results/grand_ppo_v8"),
    out_path: Path = Path("research/grand_ppo/results_v8.json"),
) -> dict:
    assert_disjoint_proc_theaters()
    assert_disjoint_panels(
        val_selection=VAL_SEEDS,
        unseen_holdout=HOLDOUT_SEEDS,
        locked_test=LOCKED_TEST_SEEDS,
    )
    t0 = time.monotonic()
    print(
        f"[v8_eval] Evaluating Stage D on unseen historical {HOLDOUT_SEEDS} + unseen procedural {len(PROC_BENCH_DEV_SITES)} theaters "
        f"(LOCKED_TEST sealed)",
        flush=True,
    )

    specs = [
        # Track D2 (100% demo-free Waterloo France rhythmic discovery & DAgger distillation)
        ("v8_wf_dist", root / "v8_wf_discovery" / "distilled.pt", False, (29,)),
        ("v8_wf_ppo_best", root / "v8_wf_discovery" / "ppo_refine" / "best_val.pt", False, (29, 31)),
        ("v8_wf_ppo_det", root / "v8_wf_discovery" / "ppo_refine" / "best_val_det.pt", False, (29, 31)),
        ("v8_wf_dagger_r1", root / "v8_wf_dagger" / "dagger_r1.pt", False, (29,)),
        ("v8_wf_dagger_r2", root / "v8_wf_dagger" / "dagger_r2.pt", False, (29, 31)),
        # Track D1 (100% demo-free Multi-Theater Procedural + Historical Generalists, 2 seeds)
        ("v8_multi_s137_dist", root / "v8_multi_s137" / "distilled.pt", False, (29,)),
        ("v8_multi_s137_comb", root / "v8_multi_s137" / "ppo_refine" / "best_combined.pt", False, (29, 31)),
        ("v8_multi_s137_best", root / "v8_multi_s137" / "ppo_refine" / "best_val.pt", False, (29, 31)),
        ("v8_multi_s137_det", root / "v8_multi_s137" / "ppo_refine" / "best_val_det.pt", False, (29,)),
        ("v8_exit2_s137", root / "v8_exit2_s137" / "distilled_iter2.pt", False, (29, 31)),
        ("v8_multi_s42_dist", root / "v8_multi_s42" / "distilled.pt", False, (29,)),
        ("v8_multi_s42_comb", root / "v8_multi_s42" / "ppo_refine" / "best_combined.pt", False, (29, 31)),
        ("v8_multi_s42_best", root / "v8_multi_s42" / "ppo_refine" / "best_val.pt", False, (29, 31)),
        ("v8_exit2_s42", root / "v8_exit2_s42" / "distilled_iter2.pt", False, (29, 31)),
        # Prior-stage anchors for paired contrasts
        ("v7_s137_anchor", Path("results/grand_ppo_v7/v7_s137_recurrent/ppo_refine/best_val.pt"), False, (29,)),
        ("v7_s42_anchor", Path("results/grand_ppo_v7/v7_s42_recurrent/ppo_refine/best_val.pt"), False, (29,)),
        ("v6_s137_anchor", Path("results/grand_ppo_v6/v6_s137_recurrent/best_val.pt"), False, (29,)),
    ]

    entries: dict[str, dict] = {}
    raw_hist_stoch: dict[str, list[dict]] = {}
    raw_hist_det: dict[str, list[dict]] = {}
    proc_eval: dict[str, dict] = {}
    raw_proc_stoch: dict[str, list[dict]] = {}
    raw_proc_det: dict[str, list[dict]] = {}
    loaded: dict[str, tuple] = {}
    hist_cache: dict[str, tuple[dict, dict]] = {}
    proc_cache: dict[str, tuple[dict, dict]] = {}

    with ProcVecGrandEnv(16) as pvec:
        for name, ckpt, is_imit, ctrl_seeds in specs:
            if not ckpt.exists():
                print(f"  [skip] missing {ckpt}", flush=True)
                continue
            model, cfg, sha = _load_v3_model(ckpt)
            arm = cfg.get("arm", "waypoint-turn")
            loaded[name] = (model, arm)

            if sha in hist_cache:
                ev_s, ev_d = hist_cache[sha]
            else:
                ev_s = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True, belief_mode="intact")
                ev_d = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True, belief_mode="intact")
                hist_cache[sha] = (ev_s, ev_d)
            raw_hist_stoch[name] = ev_s["per_game"]
            raw_hist_det[name] = ev_d["per_game"]

            ctrl_s = {f"seed_{cs}": _run_matched_control(arm, ev_s["per_game"], HOLDOUT_SEEDS, cs) for cs in ctrl_seeds}
            ctrl_d = {f"seed_{cs}": _run_matched_control(arm, ev_d["per_game"], HOLDOUT_SEEDS, cs) for cs in ctrl_seeds}

            if sha in proc_cache:
                pv_s, pv_d = proc_cache[sha]
            else:
                pv_s = evaluate_vs_staff_sites(model, arm, PROC_BENCH_DEV_SITES, PROC_EVAL_SEEDS, deterministic=False, belief_mode="intact", vec=pvec)
                pv_d = evaluate_vs_staff_sites(model, arm, PROC_BENCH_DEV_SITES, PROC_EVAL_SEEDS, deterministic=True, belief_mode="intact", vec=pvec)
                proc_cache[sha] = (pv_s, pv_d)
            raw_proc_stoch[name] = pv_s["per_game"]
            raw_proc_det[name] = pv_d["per_game"]
            proc_eval[name] = {"stoch": _strip_per_game(pv_s), "det": _strip_per_game(pv_d)}

            rel_ckpt = str(ckpt.relative_to(root)) if ckpt.is_relative_to(root) else str(ckpt)
            entries[name] = {
                "arm": arm,
                "is_imitation_control": is_imit,
                "recurrent": isinstance(model, GrandRecurrentPlanPolicy),
                "checkpoint": rel_ckpt,
                "weights_sha256": sha,
                "params": sum(p.numel() for p in model.parameters()),
                "train_meta": _extract_v8_meta(ckpt),
                "holdout_stoch": staff_summary(ev_s),
                "holdout_det": staff_summary(ev_d),
                "matched_controls_stoch": ctrl_s,
                "matched_controls_det": ctrl_d,
            }
            ws0_s = ev_s["by_site"]["waterloo"]["side_0"]["score"]
            ws0_d = ev_d["by_site"]["waterloo"]["side_0"]["score"]
            print(
                f"  {name:22s} | hist st={ev_s['score']:.4f}(W0={ws0_s:.2f}) dt={ev_d['score']:.4f}(W0={ws0_d:.2f},org={ev_d['lost_org_rate']:.2f}) "
                f"| UNSEEN PROC st={pv_s['score']:.4f} dt={pv_d['score']:.4f}(m={pv_d['mean_margin']:+.2f},org={pv_d['lost_org_rate']:.2f})",
                flush=True,
            )

    # Paired contrasts (procedural generalization lifts & historical retention)
    paired_contrasts: dict[str, dict] = {}
    for cand, ref in (
        ("v8_multi_s137_comb", "v7_s137_anchor"),
        ("v8_multi_s137_best", "v7_s137_anchor"),
        ("v8_multi_s137_comb", "v6_s137_anchor"),
        ("v8_exit2_s137", "v7_s137_anchor"),
        ("v8_exit2_s137", "v6_s137_anchor"),
        ("v8_exit2_s137", "v8_multi_s137_comb"),
        ("v8_multi_s42_comb", "v7_s42_anchor"),
        ("v8_multi_s42_best", "v7_s42_anchor"),
        ("v8_exit2_s42", "v7_s42_anchor"),
        ("v8_exit2_s42", "v8_multi_s42_comb"),
        ("v8_wf_ppo_best", "v7_s137_anchor"),
        ("v8_wf_ppo_det", "v7_s137_anchor"),
        ("v8_wf_dagger_r2", "v7_s137_anchor"),
    ):
        if cand in raw_proc_det and ref in raw_proc_det:
            paired_contrasts[f"{cand}_vs_{ref}_proc_det"] = _paired_ci_sites(raw_proc_det[cand], raw_proc_det[ref])
            paired_contrasts[f"{cand}_vs_{ref}_proc_stoch"] = _paired_ci_sites(raw_proc_stoch[cand], raw_proc_stoch[ref])
            paired_contrasts[f"{cand}_vs_{ref}_hist_det"] = _paired_ci(raw_hist_det[cand], raw_hist_det[ref], HOLDOUT_SEEDS)
            paired_contrasts[f"{cand}_vs_{ref}_hist_stoch"] = _paired_ci(raw_hist_stoch[cand], raw_hist_stoch[ref], HOLDOUT_SEEDS)

    # Unseen-pivot (T29) deceptive check on top Stage D checkpoints
    ns_eval: dict[str, dict] = {}
    for name in ("v8_exit2_s137", "v8_exit2_s42", "v8_multi_s137_comb", "v8_wf_dagger_r2", "v8_wf_ppo_best"):
        if name not in loaded:
            continue
        model, arm = loaded[name]
        ev_ns_s = evaluate_vs_nonstationary(model, arm, HOLDOUT_SEEDS, deterministic=False, belief_mode="intact")
        ev_ns_d = evaluate_vs_nonstationary(model, arm, HOLDOUT_SEEDS, deterministic=True, belief_mode="intact")
        ns_eval[name] = {"stoch": _strip_per_game(ev_ns_s), "det": _strip_per_game(ev_ns_d)}
        print(
            f"  [NS-29] {name:22s} | st={ev_ns_s['score']:.4f} (m={ev_ns_s['mean_margin']:+.2f}) | dt={ev_ns_d['score']:.4f} (m={ev_ns_d['mean_margin']:+.2f})",
            flush=True,
        )

    # H2H vs 4x larger Grand PPO v2.1
    v21_ckpt = Path("results/grand_ppo_v21/best_val.pt")
    h2h_vs_v21: dict[str, dict] = {}
    if v21_ckpt.exists():
        for name in ("v8_exit2_s137", "v8_exit2_s42", "v8_multi_s137_comb", "v8_wf_dagger_r2", "v8_wf_ppo_best"):
            if name not in loaded:
                continue
            model, arm = loaded[name]
            res_s = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=False, deterministic_v21=False, belief_mode="intact")
            res_d = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=True, deterministic_v21=True, belief_mode="intact")
            h2h_vs_v21[name] = {"stoch_vs_stoch": res_s, "det_vs_det": res_d}
            print(
                f"  [H2H  ] {name:22s} vs v2.1: st={res_s['score']:.4f} ({res_s['mean_margin']:+.2f}) | dt={res_d['score']:.4f} ({res_d['mean_margin']:+.2f})",
                flush=True,
            )

    # Also evaluate the demo-free evolutionary rhythmic macro-schedule itself on unseen Waterloo France (82009-82016)
    wf_sched_eval: dict | None = None
    wf_meta_path = root / "v8_wf_discovery" / "wf_discovery_meta.json"
    if wf_meta_path.exists():
        wfm = json.loads(wf_meta_path.read_text())
        if "best_schedule" in wfm:
            sched = RhythmicMacroSchedule(**wfm["best_schedule"])
            with ProcVecGrandEnv(8) as svec:
                h_sums, _, _ = eval_schedules_parallel(svec, [sched], HOLDOUT_SEEDS, site="waterloo", side=0)
                v_sums, _, _ = eval_schedules_parallel(svec, [sched], VAL_SEEDS, site="waterloo", side=0)
            wf_sched_eval = {
                "is_imitation_control": False,
                "schedule": wfm["best_schedule"],
                "train_16g": wfm.get("confirm_16g"),
                "val_8g": v_sums[0],
                "holdout_8g": h_sums[0],
            }
            print(
                f"  [WF-SCHED] demo-free discovered schedule | train16={wfm['confirm_16g']['score']:.4f} | "
                f"val8={v_sums[0]['score']:.4f} (m={v_sums[0]['margin']:+.2f}) | "
                f"HOLDOUT8={h_sums[0]['score']:.4f} ({h_sums[0]['wins']}W/{h_sums[0]['draws']}D, m={h_sums[0]['margin']:+.2f}, coll={h_sums[0]['collapsed']:.2f})",
                flush=True,
            )

    archive = {
        "schema": "grand_ppo_v8_stage_d_results_v1",
        "engine_sha256": engine_sha256(),
        "val_selection_seeds": VAL_SEEDS,
        "unseen_holdout_seeds": HOLDOUT_SEEDS,
        "unseen_pivot_turn": UNSEEN_PIVOT_TURN,
        "proc_train_sites": list(PROC_TRAIN_SITES),
        "proc_val_sites": list(PROC_VAL_SITES),
        "proc_bench_dev_sites": list(PROC_BENCH_DEV_SITES),
        "proc_eval_seeds": PROC_EVAL_SEEDS,
        "locked_test_seeds_untouched": True,
        "locked_test_seed_range": [int(LOCKED_TEST_SEEDS[0]), int(LOCKED_TEST_SEEDS[-1])],
        "wf_discovered_schedule_holdout": wf_sched_eval,
        "models_holdout": entries,
        "proc_bench_dev_holdout": proc_eval,
        "nonstationary_holdout": ns_eval,
        "paired_contrasts_holdout": paired_contrasts,
        "h2h_vs_v21_holdout": h2h_vs_v21,
        "eval_seconds": round(time.monotonic() - t0, 2),
    }
    out_path.write_text(json.dumps(archive, indent=2, allow_nan=False) + "\n")
    print(f"[v8_eval] Wrote {out_path} in {archive['eval_seconds']/60:.1f}m", flush=True)
    return archive


if __name__ == "__main__":
    run_v8_eval()
