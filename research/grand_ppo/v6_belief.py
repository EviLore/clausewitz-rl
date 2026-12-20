"""Grand ExIt v6 (Stage B): Learned Recurrent Temporal Belief & Matched Controls.

Tests whether adding a learned GRU temporal belief encoder over strictly public per-turn
field reports (`GrandRecurrentPlanPolicy`, ~466k params, exact causal BPTT over [32, 24]
public history) improves full 64x64 grand-campaign play beyond:
  1. Entropy-sharpened Markov KL-PPO (`GrandPlanPolicy`, 436k params, `ent_coef=0.0`), and
  2. Exact parameter-matched nonlinear current-only control (`GrandRecurrentPlanPolicy`
     with `belief_mode='current_only'`, ~466k params seeing only the current report `r_t`).

Supports two strictly separated tracks:
  - Track A (`factorial`, 100% demonstration-free): 3-arm x 2-seed matched Stage B factorial
    starting from our 100% demo-free v5 ExIt checkpoints (`v5_s42_exit` & `v5_s137_exit`) on
    strictly disjoint training seeds (`114001+` and `114201+`).
  - Track B (`waterloo_france`, strictly labeled `is_imitation_control=True`): targeted
    Waterloo France (`side_0`) recurrent ExIt + seat-masked KL + recurrent KL-PPO vs. exact
    parameter-matched `current_only` control starting from `bc_kl_ppo/best_val.pt`.

LOCKED_TEST_SEEDS [92001-92016] are strictly enforced disjoint and never consulted.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
)

from .plans import GrandRecurrentPlanPolicy
from .v3 import JOBS
from .v3_train import _fmt_sites, evaluate_vs_staff, train_v31
from .v5_exit import distill_exit_v5, search_episode_v5
from .v6_protocol import (
    TRACK_B_START,
    completed_arm,
    factorial_panels,
    initial_checkpoints,
    validate_waterloo_panels,
)
from .vec_env import VecGrandEnv


def _to_current_only_buffer(examples: list[dict]) -> list[dict]:
    """Return a copy of examples with belief_seq replaced by repeating the current frame r_t."""
    out: list[dict] = []
    for row in examples:
        st = dict(row["state"])
        if "belief_seq" in st:
            seq = st["belief_seq"].copy()
            L = max(1, int(st["belief_len"]))
            if L > 1:
                seq[:L] = seq[L - 1 : L]
            st["belief_seq"] = seq
        out.append({**row, "state": st})
    return out


def run_v6_factorial(
    out_root: Path = Path("results/grand_ppo_v6"),
    *,
    seeds: tuple[int, ...] = (42, 137),
    updates: int = 45,
    eval_every: int = 15,
    kl_start: float = 0.06,
    kl_end: float = 0.015,
    ent_coef: float = 0.0,
    lr_start: float = 6e-5,
    lr_end: float = 1e-5,
    belief_hidden: int = 64,
    device: str = "mps",
) -> dict:
    """Run 100% demo-free 3-arm x 2-seed matched Stage B factorial from v5 ExIt checkpoints."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    val_list = list(DEV_EVAL_SEEDS[:8])

    # Check both replicates before spending any simulator time on the first.
    panels = factorial_panels(seeds, updates)
    checkpoints = initial_checkpoints(seeds)
    arms = (
        ("markov_sharp", False, "intact"),
        ("current_only", True, "current_only"),
        ("recurrent", True, "intact"),
    )

    results: dict[str, dict] = {}
    for sd in seeds:
        init_ckpt, train_start = checkpoints[sd], panels[sd].start
        init_sha = hashlib.sha256(init_ckpt.read_bytes()).hexdigest()
        for arm_name, is_rec, b_mode in arms:
            run_tag = f"v6_s{sd}_{arm_name}"
            run_dir = out_root / run_tag
            expected = {
                "tag": run_tag, "seed": sd, "updates": updates, "eval_every": eval_every,
                "train_seed_range": [train_start, panels[sd][-1]], "dev_seeds": val_list,
                "recurrent": is_rec, "belief_hidden": belief_hidden if is_rec else None,
                "belief_mode": b_mode if is_rec else None, "init_weights_sha256": init_sha,
                "lr_start": lr_start, "lr_end": lr_end, "ent_coef": ent_coef,
                "kl_coef_start": kl_start, "kl_coef_end": kl_end,
            }
            saved = completed_arm(run_dir, expected)
            if saved is not None:
                print(f"[v6_factorial] Skipping already-completed {run_tag}", flush=True)
                results[run_tag] = saved
                continue
            print(
                f"\n[v6_factorial] Launching {run_tag} (recurrent={is_rec}, belief_mode={b_mode}, "
                f"ent={ent_coef}, kl={kl_start}->{kl_end}, upd={updates}, start={train_start})",
                flush=True,
            )
            summary = train_v31(
                run_dir,
                "waypoint-turn",
                updates=updates,
                seeds_per_update=2,
                width=32,
                epochs=3,
                batch_size=128,
                lr_start=lr_start,
                lr_end=lr_end,
                ent_coef=ent_coef,
                pbrs_coef=0.10,
                margin_coef=0.25,
                sp_start=0.0,
                sp_end=0.0,
                minibatches_per_epoch=8,
                eval_every=eval_every,
                val_seeds=val_list,
                seed=sd,
                train_start=train_start,
                device=device,
                init_ckpt=init_ckpt,
                kl_coef_start=kl_start,
                kl_coef_end=kl_end,
                recurrent=is_rec,
                belief_hidden=belief_hidden,
                belief_mode=b_mode,
                belief_lr_mult=4.0 if is_rec else 1.0,
                eval_det_val=True,
                tag=run_tag,
            )
            results[run_tag] = summary
    return results


def run_v6_waterloo_france(
    out_root: Path = Path("results/grand_ppo_v6"),
    *,
    init_ckpt: Path = Path("results/grand_ppo_v31/bc_kl_ppo_waypoint_turn/best_val.pt"),
    n_wf_seeds: int = 36,
    n_ret_seeds: int = 3,
    wf_train_start: int = TRACK_B_START,
    ret_train_start: int = TRACK_B_START + 100,
    ppo_train_start: int = TRACK_B_START + 200,
    ppo_updates: int = 30,
    distill_epochs: int = 14,
    belief_hidden: int = 64,
    pop_size: int = 24,
    n_workers: int = 12,
    seed: int = 42,
    val_seeds: list[int] | None = None,
    device: str = "mps",
) -> dict:
    """Track B (is_imitation_control=True): Targeted Waterloo France Recurrent ExIt+KL-PPO vs Current-Only."""
    out_root = Path(out_root)
    wf_root = out_root / "wf_track_b"
    wf_root.mkdir(parents=True, exist_ok=True)
    val_list = list(val_seeds) if val_seeds is not None else list(DEV_EVAL_SEEDS[:8])

    wf_seeds = list(range(wf_train_start, wf_train_start + n_wf_seeds))
    ret_seeds = list(range(ret_train_start, ret_train_start + n_ret_seeds))
    ppo_seeds = list(range(ppo_train_start, ppo_train_start + ppo_updates * 2))
    validate_waterloo_panels(wf_seeds, ret_seeds, ppo_seeds, val_list)

    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")
    blob = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    init_sha = hashlib.sha256(init_ckpt.read_bytes()).hexdigest()
    search_pol = GrandRecurrentPlanPolicy(width=int(blob["config"]["width"]), belief_hidden=belief_hidden).eval()
    if "belief_gru.weight_ih_l0" in blob["model"]:
        search_pol.load_state_dict(blob["model"])
    else:
        search_pol.load_markov_weights(blob["model"], zero_init_belief=True)

    buf_path = wf_root / "wf_search_buffer.pt"
    meta_path = wf_root / "wf_search_meta.json"
    if buf_path.exists() and meta_path.exists():
        examples = torch.load(buf_path, map_location="cpu", weights_only=False)
        search_meta = json.loads(meta_path.read_text())
        print(f"[v6_wf] Loaded cached search buffer ({len(examples)} ex, {search_meta['cum_sims']} sims)", flush=True)
    else:
        t0 = time.monotonic()
        rng = np.random.default_rng(seed * 7331 + 11)
        examples = []
        cum_sims = 0
        cum_sim_turns = 0
        wf_wins = wf_draws = 0
        wf_margins: list[float] = []
        wf_fallbacks: list[tuple[float, list[dict]]] = []
        ret_scores: list[float] = []
        with VecGrandEnv(n_workers) as vec:
            for sd in wf_seeds:
                ex, st, fb = search_episode_v5(
                    vec,
                    "waterloo",
                    sd,
                    0,
                    policy=search_pol,
                    rng=rng,
                    pop_size=pop_size,
                    quiet_stop_stride=4,
                    policy_seed=seed * 19 + 1,
                    include_belief=True,
                )
                cum_sims += st["sims"]
                cum_sim_turns += st["sim_turns"]
                wf_margins.append(st["margin"])
                if st["reward"] > 0 and not st["collapsed"]:
                    wf_wins += 1
                elif st["reward"] == 0 and not st["collapsed"]:
                    wf_draws += 1
                if ex:
                    for row in ex:
                        row["kl_mask"] = 0.0
                        row["iter"] = 1
                    examples.extend(ex)
                elif fb:
                    for row in fb:
                        row["kl_mask"] = 0.0
                        row["iter"] = 1
                    wf_fallbacks.append((float(st["margin"]), fb))
            if (wf_wins + wf_draws) < 6 and wf_fallbacks:
                wf_fallbacks.sort(key=lambda t: t[0], reverse=True)
                need = 6 - (wf_wins + wf_draws)
                for _m, fb_ex in wf_fallbacks[:need]:
                    examples.extend(fb_ex)
            for sd in ret_seeds:
                for site, side in JOBS:
                    if site == "waterloo" and side == 0:
                        continue
                    ex, st, _fb = search_episode_v5(
                        vec,
                        site,
                        sd,
                        side,
                        policy=search_pol,
                        rng=rng,
                        pop_size=pop_size,
                        quiet_stop_stride=4,
                        policy_seed=seed * 19 + 2,
                        include_belief=True,
                    )
                    cum_sims += st["sims"]
                    cum_sim_turns += st["sim_turns"]
                    ret_scores.append((st["reward"] + 1.0) / 2.0)
                    for row in ex:
                        row["kl_mask"] = 1.0
                        row["iter"] = 1
                    examples.extend(ex)

        search_meta = {
            "is_imitation_control": True,
            "init_ckpt": str(init_ckpt),
            "init_weights_sha256": init_sha,
            "wf_seeds": [wf_seeds[0], wf_seeds[-1]],
            "ret_seeds": [ret_seeds[0], ret_seeds[-1]],
            "wf_games": len(wf_seeds),
            "wf_wins": wf_wins,
            "wf_draws": wf_draws,
            "wf_score": round((wf_wins + 0.5 * wf_draws) / max(len(wf_seeds), 1), 4),
            "wf_mean_margin": round(float(np.mean(wf_margins)), 3) if wf_margins else 0.0,
            "other5_games": len(ret_scores),
            "other5_score": round(float(np.mean(ret_scores)), 4) if ret_scores else 0.0,
            "cum_searched_games": len(wf_seeds) + len(ret_scores),
            "cum_sims": cum_sims,
            "cum_sim_turns": cum_sim_turns,
            "buffer_size": len(examples),
            "search_seconds": round(time.monotonic() - t0, 2),
        }
        torch.save(examples, buf_path)
        meta_path.write_text(json.dumps(search_meta, indent=2, allow_nan=False) + "\n")
        print(
            f"[v6_wf] SEARCH DONE in {search_meta['search_seconds']/60:.1f}m | "
            f"W_s0={wf_wins}W/{wf_draws}D/{len(wf_seeds)}g ({search_meta['wf_score']:.3f}, m={search_meta['wf_mean_margin']:+.2f}) | "
            f"other5={search_meta['other5_score']:.3f} | buf={len(examples)} sims={cum_sims:,}",
            flush=True,
        )

    # Train two matched Track B arms on the exact same buffer: recurrent (intact) vs current_only
    arm_results: dict[str, dict] = {}
    for arm_name, b_mode, arm_buf in (
        ("v6_wf_recurrent", "intact", examples),
        ("v6_wf_current_only", "current_only", _to_current_only_buffer(examples)),
    ):
        arm_dir = out_root / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        dist_ckpt = arm_dir / "distilled.pt"
        if not dist_ckpt.exists():
            torch.manual_seed(seed)
            model = GrandRecurrentPlanPolicy(width=int(blob["config"]["width"]), belief_hidden=belief_hidden).to(dev)
            model.load_markov_weights(blob["model"], zero_init_belief=True)
            ref = copy.deepcopy(model).to(dev).eval()
            for p in ref.parameters():
                p.requires_grad_(False)
            d_hist = distill_exit_v5(
                model,
                arm_buf,
                current_iter=1,
                recency_decay=1.0,
                stop_weight_cap=1.40,
                iter_ref_model=ref,
                iter_kl_coef=0.15,
                epochs=distill_epochs,
                min_opt_steps=200,
                lr=3e-4,
                weight_decay=1e-3,
                seed=seed + 7,
            )
            with VecGrandEnv(n_workers) as vec:
                ev_s = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False, belief_mode=b_mode)
                ev_d = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode=b_mode)
            cfg = {
                "tag": arm_name,
                "arm": "waypoint-turn",
                "width": int(blob["config"]["width"]),
                "recurrent": True,
                "belief_hidden": belief_hidden,
                "belief_mode": b_mode,
                "is_imitation_control": True,
                "init_ckpt": str(init_ckpt),
                "init_weights_sha256": init_sha,
            }
            torch.save({"config": cfg, "model": model.state_dict()}, dist_ckpt)
            (arm_dir / "distill_summary.json").write_text(
                json.dumps(
                    {
                        "config": cfg,
                        "search_meta": search_meta,
                        "distill_history": d_hist,
                        "val_stoch": ev_s,
                        "val_det": ev_d,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            print(
                f"[{arm_name}] DISTILLED nll={d_hist[-1]['nll']:.3f} kl={d_hist[-1]['kl_loss']:.3f} | "
                f"val_st={ev_s['score']:.4f} ({_fmt_sites(ev_s, per_side=True)}) | "
                f"val_dt={ev_d['score']:.4f} ({_fmt_sites(ev_d, per_side=True)})",
                flush=True,
            )

        ppo_dir = arm_dir / "ppo_refine"
        if (ppo_dir / "summary.json").exists():
            ppo_sum = json.loads((ppo_dir / "summary.json").read_text())
        else:
            ppo_sum = train_v31(
                ppo_dir,
                "waypoint-turn",
                updates=ppo_updates,
                seeds_per_update=2,
                width=int(blob["config"]["width"]),
                epochs=3,
                batch_size=128,
                lr_start=5e-5,
                lr_end=1e-5,
                ent_coef=0.0,
                pbrs_coef=0.10,
                margin_coef=0.25,
                sp_start=0.0,
                sp_end=0.0,
                minibatches_per_epoch=8,
                eval_every=max(1, min(10, ppo_updates)),
                val_seeds=val_list,
                seed=seed,
                train_start=ppo_train_start,
                device=device,
                init_ckpt=dist_ckpt,
                kl_coef_start=0.06,
                kl_coef_end=0.02,
                recurrent=True,
                belief_hidden=belief_hidden,
                belief_mode=b_mode,
                belief_lr_mult=2.0,
                eval_det_val=True,
                tag=f"{arm_name}_ppo",
            )
        arm_results[arm_name] = {"search_meta": search_meta, "ppo_summary": ppo_sum}

    return arm_results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("factorial", "waterloo_france", "all"), default="all")
    p.add_argument("--out", type=Path, default=Path("results/grand_ppo_v6"))
    p.add_argument("--updates", type=int, default=45)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--wf-seeds", type=int, default=36)
    p.add_argument("--wf-ppo-updates", type=int, default=30)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    args = p.parse_args()
    if args.mode in ("factorial", "all"):
        run_v6_factorial(args.out, updates=args.updates, eval_every=args.eval_every, device=args.device)
    if args.mode in ("waterloo_france", "all"):
        run_v6_waterloo_france(
            args.out,
            n_wf_seeds=args.wf_seeds,
            ppo_updates=args.wf_ppo_updates,
            device=args.device,
        )
