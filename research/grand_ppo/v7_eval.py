"""Unseen holdout (82009-82016) & unseen-pivot non-stationary evaluation for Grand ExIt v7 (Stage C).

Evaluates:
1. Track C1 (100% demo-free super-staff push): v7_s42 and v7_s137 (distilled, best_val, best_val_det)
   vs stationary `staff` (stoch & det), matched tempo controls, Waterloo France activity, and H2H vs v2.1.
2. Track C2 (100% demo-free non-stationary factorial): v7_ns_recurrent vs v7_ns_current_only (plus v6_s42
   baseline) on BOTH stationary `staff` AND unseen pivot-turn (`pivot=29`) non-stationary deceptive opponents.
3. Within-weights causal history ablations (`intact` vs `scrambled_past` vs `current_only`) on BOTH
   stationary `staff` AND unseen-pivot non-stationary deceptive opponents — directly testing whether
   chronological order memory (`intact > scrambled_past`) emerges once opponents execute mid-battle pivots.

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
from .v3_train import JOBS, evaluate_h2h_vs_v21, evaluate_vs_staff, play_episodes
from .v6_protocol import staff_summary
from .v7_scale import DECEPTIVE_STYLES, ScriptedNonStationaryOpponent
from .vec_env import VecGrandEnv

UNSEEN_PIVOT_TURN = 29


def _extract_v7_meta(ckpt: Path) -> dict:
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


def evaluate_vs_nonstationary(
    model,
    arm: str,
    seeds: list[int],
    *,
    styles: tuple[str, ...] = DECEPTIVE_STYLES,
    pivot_turn: int = UNSEEN_PIVOT_TURN,
    deterministic: bool = False,
    belief_mode: str = "intact",
    policy_seed: int = 101,
    scramble_seed: int = 707,
) -> dict:
    """Evaluate a model across all 4 deceptive opponent styles on unseen pivot_turn and holdout seeds."""
    per_game: list[dict] = []
    by_style: dict[str, dict] = {}
    with VecGrandEnv(len(JOBS)) as vec:
        for st_idx, style in enumerate(styles):
            st_recs: list[dict] = []
            opp = ScriptedNonStationaryOpponent(style=style, pivot_turn=pivot_turn, cadence=4)
            specs = [(None, opp)] * len(JOBS)
            for sd in seeds:
                _, recs = play_episodes(
                    vec,
                    model,
                    arm,
                    [sd],
                    training=False,
                    policy_seed=policy_seed,
                    deterministic=deterministic,
                    opp_specs=specs,
                    belief_mode=belief_mode,
                    scramble_seed=scramble_seed + st_idx * 17,
                )
                for r in recs:
                    row = dict(r)
                    row["style"] = style
                    row["pivot_turn"] = pivot_turn
                    row["score"] = (float(r["reward"]) + 1.0) / 2.0
                    st_recs.append(row)
                    per_game.append(row)
            by_style[style] = {
                "games": len(st_recs),
                "score": round(float(np.mean([r["score"] for r in st_recs])), 4),
                "mean_margin": round(float(np.mean([r["margin"] for r in st_recs])), 2),
                "lost_org_rate": round(float(np.mean([1.0 if r["collapsed"] else 0.0 for r in st_recs])), 4),
            }
    return {
        "games": len(per_game),
        "pivot_turn": pivot_turn,
        "belief_mode": belief_mode,
        "deterministic": deterministic,
        "score": round(float(np.mean([r["score"] for r in per_game])), 4),
        "mean_margin": round(float(np.mean([r["margin"] for r in per_game])), 2),
        "lost_org_rate": round(float(np.mean([1.0 if r["collapsed"] else 0.0 for r in per_game])), 4),
        "by_style": by_style,
        "per_game": per_game,
    }


def _paired_ci_ns(rows_a: list[dict], rows_b: list[dict], seeds: list[int], n_boot: int = 2000) -> dict:
    """Seed-clustered paired bootstrap CI across all (style, seed, site, side) games."""
    by_seed_a = {sd: [] for sd in seeds}
    by_seed_b = {sd: [] for sd in seeds}
    for ra, rb in zip(rows_a, rows_b, strict=True):
        assert (ra["style"], ra["seed"], ra["site"], ra["side"]) == (
            rb["style"],
            rb["seed"],
            rb["site"],
            rb["side"],
        )
        by_seed_a[int(ra["seed"])].append(float(ra["score"]))
        by_seed_b[int(rb["seed"])].append(float(rb["score"]))
    sd_diffs = np.array([np.mean(by_seed_a[sd]) - np.mean(by_seed_b[sd]) for sd in seeds], dtype=np.float64)
    rng = np.random.default_rng(12345)
    idx = rng.integers(0, len(seeds), size=(n_boot, len(seeds)))
    boots = sd_diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    ma = float(np.mean([r["score"] for r in rows_a]))
    mb = float(np.mean([r["score"] for r in rows_b]))
    return {
        "n_games": len(rows_a),
        "mean_a": round(ma, 4),
        "mean_b": round(mb, 4),
        "diff": round(ma - mb, 4),
        "ci95_seed_clustered": [round(float(lo), 4), round(float(hi), 4)],
    }


def _strip_per_game(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "per_game"}


def run_v7_eval(
    root: Path = Path("results/grand_ppo_v7"),
    out_path: Path = Path("research/grand_ppo/results_v7.json"),
) -> dict:
    assert_disjoint_panels(
        val_selection=VAL_SEEDS,
        unseen_holdout=HOLDOUT_SEEDS,
        locked_test=LOCKED_TEST_SEEDS,
    )
    t0 = time.monotonic()
    print(f"[v7_eval] Evaluating Stage C checkpoints on unseen {HOLDOUT_SEEDS} + unseen pivot={UNSEEN_PIVOT_TURN} (LOCKED_TEST sealed)", flush=True)

    specs = [
        # Track C1 (100% demo-free super-staff push)
        ("v7_s42_dist", root / "v7_s42_recurrent" / "distilled.pt", False, "intact", (29,)),
        ("v7_s42_ppo_best", root / "v7_s42_recurrent" / "ppo_refine" / "best_val.pt", False, "intact", (29, 31)),
        ("v7_s42_ppo_det", root / "v7_s42_recurrent" / "ppo_refine" / "best_val_det.pt", False, "intact", (29, 31)),
        ("v7_s137_dist", root / "v7_s137_recurrent" / "distilled.pt", False, "intact", (29,)),
        ("v7_s137_ppo_best", root / "v7_s137_recurrent" / "ppo_refine" / "best_val.pt", False, "intact", (29, 31)),
        ("v7_s137_ppo_det", root / "v7_s137_recurrent" / "ppo_refine" / "best_val_det.pt", False, "intact", (29, 31)),
        ("v7_s137_ppo_final", root / "v7_s137_recurrent" / "ppo_refine" / "final.pt", False, "intact", (29,)),
        # Track C2 (100% demo-free non-stationary factorial — evaluate final u45 after 540 mixed games!)
        ("v7_ns_recurrent_final", root / "v7_ns_recurrent" / "final.pt", False, "intact", (29, 31)),
        ("v7_ns_current_only_final", root / "v7_ns_current_only" / "final.pt", False, "current_only", (29, 31)),
        # Stage B anchor for direct paired comparison on non-stationary suite
        ("v6_s42_anchor", Path("results/grand_ppo_v6/v6_s42_recurrent/best_val.pt"), False, "intact", (29,)),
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

        rel_ckpt = str(ckpt.relative_to(root)) if ckpt.is_relative_to(root) else str(ckpt)
        entries[name] = {
            "arm": arm,
            "is_imitation_control": is_imit,
            "recurrent": isinstance(model, GrandRecurrentPlanPolicy),
            "belief_mode_eval": b_mode,
            "belief_weight_norms": belief_norms,
            "checkpoint": rel_ckpt,
            "weights_sha256": sha,
            "params": sum(p.numel() for p in model.parameters()),
            "train_meta": _extract_v7_meta(ckpt),
            "holdout_stoch": staff_summary(ev_s),
            "holdout_det": staff_summary(ev_d),
            "matched_controls_stoch": ctrl_s,
            "matched_controls_det": ctrl_d,
        }
        cs29 = ctrl_s["seed_29"]
        cd29 = ctrl_d["seed_29"]
        ws0_s = ev_s["by_site"]["waterloo"]["side_0"]["score"]
        ws0_d = ev_d["by_site"]["waterloo"]["side_0"]["score"]
        print(
            f"  [staff] {name:26s} | st={ev_s['score']:.4f} (diff={cs29['score_diff']:+.4f}, m={ev_s['mean_margin']:+.2f}, W0={ws0_s:.2f}) | "
            f"dt={ev_d['score']:.4f} (diff={cd29['score_diff']:+.4f}, m={ev_d['mean_margin']:+.2f}, W0={ws0_d:.2f})",
            flush=True,
        )

    # Non-stationary unseen-pivot (T29) evaluation + within-weights causal ablations
    ns_eval: dict[str, dict] = {}
    ns_raw_stoch: dict[str, list[dict]] = {}
    ns_raw_det: dict[str, list[dict]] = {}
    ns_targets = (
        "v7_ns_recurrent_final",
        "v7_ns_current_only_final",
        "v7_s137_ppo_best",
        "v7_s137_ppo_det",
        "v7_s42_ppo_best",
        "v6_s42_anchor",
    )
    for name in ns_targets:
        if name not in loaded:
            continue
        model, arm, b_mode = loaded[name]
        ev_ns_s = evaluate_vs_nonstationary(model, arm, HOLDOUT_SEEDS, deterministic=False, belief_mode=b_mode)
        ev_ns_d = evaluate_vs_nonstationary(model, arm, HOLDOUT_SEEDS, deterministic=True, belief_mode=b_mode)
        ns_raw_stoch[name] = ev_ns_s["per_game"]
        ns_raw_det[name] = ev_ns_d["per_game"]
        ns_eval[name] = {
            "stoch": _strip_per_game(ev_ns_s),
            "det": _strip_per_game(ev_ns_d),
        }
        print(
            f"  [NS-29] {name:26s} | st={ev_ns_s['score']:.4f} (m={ev_ns_s['mean_margin']:+.2f}) | "
            f"dt={ev_ns_d['score']:.4f} (m={ev_ns_d['mean_margin']:+.2f})",
            flush=True,
        )

    # Within-weights causal ablations (intact vs scrambled_past vs current_only) on BOTH staff & NS-29!
    scramble_staff: dict[str, dict] = {}
    scramble_ns: dict[str, dict] = {}
    for name in ("v7_s137_ppo_best", "v7_s137_ppo_det", "v7_s42_ppo_best", "v7_ns_recurrent_final", "v6_s42_anchor"):
        if name not in loaded:
            continue
        model, arm, _bm = loaded[name]
        if not isinstance(model, GrandRecurrentPlanPolicy):
            continue
        # Stationary staff causal ablation
        scr_s = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True, belief_mode="scrambled_past")
        scr_d = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True, belief_mode="scrambled_past")
        cur_s = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=False, include_per_game=True, belief_mode="current_only")
        cur_d = evaluate_vs_staff(model, arm, HOLDOUT_SEEDS, deterministic=True, include_per_game=True, belief_mode="current_only")
        scramble_staff[name] = {
            "scrambled_past_stoch": staff_summary(scr_s),
            "scrambled_past_det": staff_summary(scr_d),
            "current_only_stoch": staff_summary(cur_s),
            "current_only_det": staff_summary(cur_d),
            "intact_minus_scrambled_stoch": _paired_ci(raw_stoch[name], scr_s["per_game"], HOLDOUT_SEEDS),
            "intact_minus_scrambled_det": _paired_ci(raw_det[name], scr_d["per_game"], HOLDOUT_SEEDS),
            "intact_minus_current_only_stoch": _paired_ci(raw_stoch[name], cur_s["per_game"], HOLDOUT_SEEDS),
            "intact_minus_current_only_det": _paired_ci(raw_det[name], cur_d["per_game"], HOLDOUT_SEEDS),
        }
        # Non-stationary unseen-pivot causal ablation
        ns_scr_s = evaluate_vs_nonstationary(model, arm, HOLDOUT_SEEDS, deterministic=False, belief_mode="scrambled_past")
        ns_scr_d = evaluate_vs_nonstationary(model, arm, HOLDOUT_SEEDS, deterministic=True, belief_mode="scrambled_past")
        ns_cur_s = evaluate_vs_nonstationary(model, arm, HOLDOUT_SEEDS, deterministic=False, belief_mode="current_only")
        ns_cur_d = evaluate_vs_nonstationary(model, arm, HOLDOUT_SEEDS, deterministic=True, belief_mode="current_only")
        scramble_ns[name] = {
            "scrambled_past_stoch": _strip_per_game(ns_scr_s),
            "scrambled_past_det": _strip_per_game(ns_scr_d),
            "current_only_stoch": _strip_per_game(ns_cur_s),
            "current_only_det": _strip_per_game(ns_cur_d),
            "intact_minus_scrambled_stoch": _paired_ci_ns(ns_raw_stoch[name], ns_scr_s["per_game"], HOLDOUT_SEEDS),
            "intact_minus_scrambled_det": _paired_ci_ns(ns_raw_det[name], ns_scr_d["per_game"], HOLDOUT_SEEDS),
            "intact_minus_current_only_stoch": _paired_ci_ns(ns_raw_stoch[name], ns_cur_s["per_game"], HOLDOUT_SEEDS),
            "intact_minus_current_only_det": _paired_ci_ns(ns_raw_det[name], ns_cur_d["per_game"], HOLDOUT_SEEDS),
        }
        ds = scramble_ns[name]["intact_minus_scrambled_stoch"]
        dc = scramble_ns[name]["intact_minus_current_only_stoch"]
        print(
            f"  [NS-ABL] {name:24s} st: intact={ds['mean_a']:.4f} vs scr={ds['mean_b']:.4f} (diff={ds['diff']:+.4f} {ds['ci95_seed_clustered']}) "
            f"| vs cur={dc['mean_b']:.4f} (diff={dc['diff']:+.4f} {dc['ci95_seed_clustered']})",
            flush=True,
        )

    # Key paired contrasts
    paired_contrasts: dict[str, dict] = {}
    if "v7_ns_recurrent_final" in ns_raw_stoch and "v7_ns_current_only_final" in ns_raw_stoch:
        paired_contrasts["v7_ns_recurrent_vs_current_only_ns_stoch"] = _paired_ci_ns(
            ns_raw_stoch["v7_ns_recurrent_final"], ns_raw_stoch["v7_ns_current_only_final"], HOLDOUT_SEEDS
        )
        paired_contrasts["v7_ns_recurrent_vs_current_only_ns_det"] = _paired_ci_ns(
            ns_raw_det["v7_ns_recurrent_final"], ns_raw_det["v7_ns_current_only_final"], HOLDOUT_SEEDS
        )
        paired_contrasts["v7_ns_recurrent_vs_current_only_staff_stoch"] = _paired_ci(
            raw_stoch["v7_ns_recurrent_final"], raw_stoch["v7_ns_current_only_final"], HOLDOUT_SEEDS
        )
        paired_contrasts["v7_ns_recurrent_vs_current_only_staff_det"] = _paired_ci(
            raw_det["v7_ns_recurrent_final"], raw_det["v7_ns_current_only_final"], HOLDOUT_SEEDS
        )
    if "v7_ns_recurrent_final" in ns_raw_stoch and "v6_s42_anchor" in ns_raw_stoch:
        paired_contrasts["v7_ns_recurrent_vs_v6_s42_ns_stoch"] = _paired_ci_ns(
            ns_raw_stoch["v7_ns_recurrent_final"], ns_raw_stoch["v6_s42_anchor"], HOLDOUT_SEEDS
        )
        paired_contrasts["v7_ns_recurrent_vs_v6_s42_staff_stoch"] = _paired_ci(
            raw_stoch["v7_ns_recurrent_final"], raw_stoch["v6_s42_anchor"], HOLDOUT_SEEDS
        )
    for k in ("v7_s42_ppo_best", "v7_s42_ppo_det", "v7_s137_ppo_best", "v7_s137_ppo_det"):
        if k in raw_stoch and "v6_s42_anchor" in raw_stoch:
            paired_contrasts[f"{k}_vs_v6_s42_staff_stoch"] = _paired_ci(raw_stoch[k], raw_stoch["v6_s42_anchor"], HOLDOUT_SEEDS)
            paired_contrasts[f"{k}_vs_v6_s42_staff_det"] = _paired_ci(raw_det[k], raw_det["v6_s42_anchor"], HOLDOUT_SEEDS)

    # H2H vs Grand PPO v2.1
    v21_ckpt = Path("results/grand_ppo_v21/best_val.pt")
    h2h_vs_v21: dict[str, dict] = {}
    if v21_ckpt.exists():
        for name in ("v7_s137_ppo_best", "v7_s137_ppo_det", "v7_s42_ppo_best", "v7_ns_recurrent_final"):
            if name not in loaded:
                continue
            model, arm, b_mode = loaded[name]
            res_s = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=False, deterministic_v21=False, belief_mode=b_mode)
            res_d = evaluate_h2h_vs_v21(model, arm, v21_ckpt, HOLDOUT_SEEDS, deterministic_v3=True, deterministic_v21=True, belief_mode=b_mode)
            h2h_vs_v21[name] = {"stoch_vs_stoch": res_s, "det_vs_det": res_d}
            print(
                f"  [H2H  ] {name:26s} vs v2.1: st={res_s['score']:.4f} ({res_s['mean_margin']:+.2f}) | dt={res_d['score']:.4f} ({res_d['mean_margin']:+.2f})",
                flush=True,
            )

    archive = {
        "schema": "grand_ppo_v7_stage_c_results_v1",
        "engine_sha256": engine_sha256(),
        "val_selection_seeds": VAL_SEEDS,
        "unseen_holdout_seeds": HOLDOUT_SEEDS,
        "unseen_pivot_turn": UNSEEN_PIVOT_TURN,
        "locked_test_seeds_untouched": True,
        "locked_test_seed_range": [int(LOCKED_TEST_SEEDS[0]), int(LOCKED_TEST_SEEDS[-1])],
        "models_holdout": entries,
        "nonstationary_holdout": ns_eval,
        "scramble_ablations_staff_holdout": scramble_staff,
        "scramble_ablations_ns_holdout": scramble_ns,
        "paired_contrasts_holdout": paired_contrasts,
        "h2h_vs_v21_holdout": h2h_vs_v21,
        "eval_seconds": round(time.monotonic() - t0, 2),
    }
    out_path.write_text(json.dumps(archive, indent=2, allow_nan=False) + "\n")
    print(f"[v7_eval] Wrote {out_path} in {archive['eval_seconds']/60:.1f}m", flush=True)
    return archive


if __name__ == "__main__":
    run_v7_eval()
