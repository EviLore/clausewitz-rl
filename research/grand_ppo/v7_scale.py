"""Grand ExIt v7 (Stage C): Demo-Free Super-Staff Push & Non-Stationary Chronological Memory.

Two strictly separated, 100% demonstration-free experiments building directly on Stage B (v6):

1. Track C1 (`superstaff_push`, 100% demo-free, 2 independent seeds s42 & s137):
   - Uses our 100% demonstration-free v6 recurrent checkpoints (`v6_s42_recurrent` and
     `v6_s137_recurrent`) as the recurrent rollout policy for 1 fresh ExIt search round
     (8 disjoint seeds x 6 seats = 48 searched games each), distills with true joint-MLE
     + anchored KL (0.12), and refines with firmer-KL (`0.10 -> 0.03`) zero-entropy
     Recurrent KL-PPO (`45` updates = `540` games) to combine v6's stochastic jump with
     v5's deterministic sharpness.

2. Track C2 (`nonstationary`, 100% demo-free matched factorial):
   - Trains exact parameter-matched `v7_ns_recurrent` (`belief_mode='intact'`) vs
     `v7_ns_current_only` (`belief_mode='current_only'`) from `v6_s42_recurrent/best_val.pt`
     against a 50% stationary `staff` + 50% non-stationary deceptive/feint opponent mixture
     (`feint-west-pivot-east`, `feint-east-pivot-west`, `delayed-center-surge`,
     `quiet-probe-then-flank` with randomized pivot turns {26, 32, 38}).
   - Tests whether true order-sensitive chronological memory (`intact > scrambled_past`)
     emerges once opponents actively feint and switch axes mid-campaign.

Seed allocation (100% disjoint inside [100001..114999]; LOCKED_TEST [92001-92016] sealed):
  - s42 search: 113201..113208 | s42 PPO: 113221..113310
  - s137 search: 113401..113408 | s137 PPO: 113421..113510
  - nonstationary PPO (both matched arms): 113601..113690
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .plans import GrandRecurrentPlanPolicy
from .v3 import JOBS, validate_seed
from .v3_train import _fmt_sites, evaluate_vs_staff, train_v31
from .v5_exit import distill_exit_v5, search_episode_v5
from .vec_env import VecGrandEnv

DECEPTIVE_STYLES = (
    "feint_west_pivot_east",
    "feint_east_pivot_west",
    "delayed_center_surge",
    "quiet_probe_then_flank",
)


@dataclass(frozen=True)
class ScriptedNonStationaryOpponent:
    """Staff-backbone non-stationary feint & flank-pivot opponent for 64x64 Clausewitz.

    Uses native `worker.cjs` `"staff"` on recovery/intervening turns so supply-return, rally
    hysteresis, and garrison protection remain staff-grade (never self-destructing), and pulses
    `{"focus": goal_hex}` on strategic cadence / pivot turns to execute genuine mid-battle axis
    reversals that require chronological memory to anticipate and counter.
    """

    style: str
    pivot_turn: int = 32
    cadence: int = 4

    def decide_orders(self, obs: dict, enc: dict):
        turn = int(obs["turn"])
        side = int(obs["side"])
        w = int(obs["width"])
        goals = obs["goals"]
        if not goals or not enc["corps"]:
            return "staff"

        units = {u["id"]: u for u in obs["units"]}
        all_u = list(units.values())
        mean_fat = float(np.mean([u["fatigue"] for u in all_u])) if all_u else 100.0
        mean_mor = float(np.mean([u["morale"] for u in all_u])) if all_u else 0.0

        by_x = sorted(goals, key=lambda g: (int(g["i"]) % w, int(g["i"])))
        west = int(by_x[0]["i"])
        east = int(by_x[-1]["i"])
        center = int(
            sorted(goals, key=lambda g: (-float(g.get("value", 1)), abs((int(g["i"]) % w) - w // 2)))[0]["i"]
        )

        is_pulse = turn == 1 or turn == self.pivot_turn or ((turn - 1) % self.cadence == 0)
        if not is_pulse:
            return "staff"

        # Protect army cohesion: whenever fatigue is high or morale low, defer to staff recovery
        if mean_fat >= 56.0 or mean_mor <= 58.0:
            return "staff"

        if self.style == "feint_west_pivot_east":
            return {"focus": west} if turn < self.pivot_turn else {"focus": east}
        if self.style == "feint_east_pivot_west":
            return {"focus": east} if turn < self.pivot_turn else {"focus": west}
        if self.style == "delayed_center_surge":
            if turn < self.pivot_turn:
                return {"focus": west} if (turn == 1 or (turn - 1) % (self.cadence * 2) == 0) else "staff"
            return {"focus": center}
        if self.style == "quiet_probe_then_flank":
            if turn < self.pivot_turn:
                # Hold fresh corps during early phase to lure reckless attacks, staff rallies tired ones
                if turn == 1 or (turn - 1) % (self.cadence * 2) == 0:
                    return [
                        {"c": int(info["corps_id"]), "mode": "hold", "target": -1}
                        for info in list(enc["corps"].values())[:4]
                    ]
                return "staff"
            unowned = sorted(
                [g for g in goals if int(g.get("owner", -1)) != side],
                key=lambda g: -float(g.get("value", 1)),
            )
            return {"focus": int(unowned[0]["i"]) if unowned else center}
        raise ValueError(f"Unknown deceptive style {self.style!r}")


def run_v7_superstaff_push(
    out_root: Path = Path("results/grand_ppo_v7"),
    *,
    seeds: tuple[int, ...] = (42, 137),
    n_search_seeds: int = 8,
    ppo_updates: int = 45,
    eval_every: int = 15,
    pop_size: int = 24,
    n_workers: int = 12,
    device: str = "mps",
) -> dict:
    """Track C1 (100% demo-free): Recurrent ExIt search from v6 + firmer-KL (0.10->0.03) Recurrent PPO."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    val_list = list(DEV_EVAL_SEEDS[:8])
    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")

    seed_blocks = {
        42: (Path("results/grand_ppo_v6/v6_s42_recurrent/best_val.pt"), 113201, 113221),
        137: (Path("results/grand_ppo_v6/v6_s137_recurrent/best_val.pt"), 113401, 113421),
    }

    all_search = []
    all_ppo = []
    for sd in seeds:
        init_ckpt, s_start, p_start = seed_blocks[sd]
        if not init_ckpt.is_file():
            raise FileNotFoundError(f"Missing v6 demo-free recurrent checkpoint: {init_ckpt}")
        all_search.extend(range(s_start, s_start + n_search_seeds))
        all_ppo.extend(range(p_start, p_start + ppo_updates * 2))
    for s in all_search + all_ppo:
        validate_seed(s, training=True)
    assert_disjoint_panels(
        v7_search=all_search,
        v7_ppo=all_ppo,
        v7_val=val_list,
        locked_test=LOCKED_TEST_SEEDS,
    )

    out: dict[str, dict] = {}
    for sd in seeds:
        init_ckpt, s_start, p_start = seed_blocks[sd]
        seed_dir = out_root / f"v7_s{sd}_recurrent"
        seed_dir.mkdir(parents=True, exist_ok=True)
        blob = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        init_sha = hashlib.sha256(init_ckpt.read_bytes()).hexdigest()
        width = int(blob["config"]["width"])
        b_hidden = int(blob["config"].get("belief_hidden") or 64)

        buf_path = seed_dir / "search_buffer.pt"
        meta_path = seed_dir / "search_meta.json"
        if buf_path.exists() and meta_path.exists():
            examples = torch.load(buf_path, map_location="cpu", weights_only=False)
            search_meta = json.loads(meta_path.read_text())
            print(f"[v7_s{sd}] Loaded cached search buffer ({len(examples)} ex, score={search_meta['search_score']:.4f})", flush=True)
        else:
            t0 = time.monotonic()
            search_pol = GrandRecurrentPlanPolicy(width=width, belief_hidden=b_hidden).eval()
            search_pol.load_state_dict(blob["model"])
            rng = np.random.default_rng(sd * 9973 + 7)
            s_seeds = list(range(s_start, s_start + n_search_seeds))
            examples = []
            fallbacks: dict[tuple[str, int], list[tuple[float, list[dict]]]] = {}
            cum_sims = cum_sim_turns = 0
            scores: list[float] = []
            wins = draws = 0
            with VecGrandEnv(n_workers) as vec:
                for gsd in s_seeds:
                    for site, side in JOBS:
                        ex, st, fb = search_episode_v5(
                            vec,
                            site,
                            gsd,
                            side,
                            policy=search_pol,
                            rng=rng,
                            pop_size=pop_size,
                            quiet_stop_stride=4,
                            policy_seed=sd * 31 + 1,
                            include_belief=True,
                        )
                        cum_sims += st["sims"]
                        cum_sim_turns += st["sim_turns"]
                        scores.append((st["reward"] + 1.0) / 2.0)
                        if st["reward"] > 0 and not st["collapsed"]:
                            wins += 1
                        elif st["reward"] == 0 and not st["collapsed"]:
                            draws += 1
                        if ex:
                            for row in ex:
                                row["iter"] = 1
                            examples.extend(ex)
                        elif fb:
                            for row in fb:
                                row["iter"] = 1
                            fallbacks.setdefault((site, side), []).append((float(st["margin"]), fb))
            # If any seat had zero wins/draws (e.g., Waterloo France), keep up to 3 top non-collapsing fallbacks
            for (site, side), fbs in fallbacks.items():
                has_seat = any(r["site"] == site and r["side"] == side for r in examples)
                if not has_seat and fbs:
                    fbs.sort(key=lambda t: t[0], reverse=True)
                    for _m, fb_ex in fbs[:3]:
                        examples.extend(fb_ex)
            search_meta = {
                "is_imitation_control": False,
                "init_ckpt": str(init_ckpt),
                "init_weights_sha256": init_sha,
                "search_seeds": [s_seeds[0], s_seeds[-1]],
                "cum_searched_games": len(scores),
                "wins": wins,
                "draws": draws,
                "search_score": round(float(np.mean(scores)), 4),
                "cum_sims": cum_sims,
                "cum_sim_turns": cum_sim_turns,
                "buffer_size": len(examples),
                "search_seconds": round(time.monotonic() - t0, 2),
            }
            torch.save(examples, buf_path)
            meta_path.write_text(json.dumps(search_meta, indent=2, allow_nan=False) + "\n")
            print(
                f"[v7_s{sd}] SEARCH DONE in {search_meta['search_seconds']/60:.1f}m | "
                f"score={search_meta['search_score']:.4f} ({wins}W/{draws}D/{len(scores)}g) | "
                f"buf={len(examples)} sims={cum_sims:,}",
                flush=True,
            )

        dist_ckpt = seed_dir / "distilled.pt"
        if not dist_ckpt.exists():
            torch.manual_seed(sd)
            model = GrandRecurrentPlanPolicy(width=width, belief_hidden=b_hidden).to(dev)
            model.load_state_dict(blob["model"])
            ref = copy.deepcopy(model).to(dev).eval()
            for p in ref.parameters():
                p.requires_grad_(False)
            d_hist = distill_exit_v5(
                model,
                examples,
                current_iter=1,
                recency_decay=1.0,
                stop_weight_cap=1.40,
                iter_ref_model=ref,
                iter_kl_coef=0.12,
                epochs=12,
                min_opt_steps=200,
                lr=2.5e-4,
                weight_decay=1e-3,
                seed=sd + 19,
            )
            with VecGrandEnv(n_workers) as vec:
                ev_s = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False, belief_mode="intact")
                ev_d = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode="intact")
            cfg = {
                "tag": f"v7_s{sd}_distilled",
                "arm": "waypoint-turn",
                "width": width,
                "recurrent": True,
                "belief_hidden": b_hidden,
                "belief_mode": "intact",
                "is_imitation_control": False,
                "init_ckpt": str(init_ckpt),
                "init_weights_sha256": init_sha,
            }
            torch.save({"config": cfg, "model": model.state_dict()}, dist_ckpt)
            (seed_dir / "distill_summary.json").write_text(
                json.dumps(
                    {"config": cfg, "search_meta": search_meta, "distill_history": d_hist, "val_stoch": ev_s, "val_det": ev_d},
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            print(
                f"[v7_s{sd}] DISTILLED nll={d_hist[-1]['nll']:.3f} kl={d_hist[-1]['kl_loss']:.3f} | "
                f"val_st={ev_s['score']:.4f} ({_fmt_sites(ev_s, per_side=True)}) | "
                f"val_dt={ev_d['score']:.4f} ({_fmt_sites(ev_d, per_side=True)})",
                flush=True,
            )

        ppo_dir = seed_dir / "ppo_refine"
        if (ppo_dir / "summary.json").exists():
            ppo_sum = json.loads((ppo_dir / "summary.json").read_text())
        else:
            ppo_sum = train_v31(
                ppo_dir,
                "waypoint-turn",
                updates=ppo_updates,
                seeds_per_update=2,
                width=width,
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
                eval_every=eval_every,
                val_seeds=val_list,
                seed=sd,
                train_start=p_start,
                device=device,
                init_ckpt=dist_ckpt,
                kl_coef_start=0.10,
                kl_coef_end=0.03,
                recurrent=True,
                belief_hidden=b_hidden,
                belief_mode="intact",
                belief_lr_mult=2.0,
                eval_det_val=True,
                tag=f"v7_s{sd}_ppo",
            )
        out[f"v7_s{sd}"] = {"search_meta": search_meta, "ppo_summary": ppo_sum}
    return out


def run_v7_nonstationary(
    out_root: Path = Path("results/grand_ppo_v7"),
    *,
    init_ckpt: Path = Path("results/grand_ppo_v6/v6_s42_recurrent/best_val.pt"),
    updates: int = 45,
    eval_every: int = 15,
    train_start: int = 113601,
    seed: int = 42,
    device: str = "mps",
) -> dict:
    """Track C2 (100% demo-free): Matched Recurrent vs Current-Only under 50% staff + 50% deceptive opponents."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    val_list = list(DEV_EVAL_SEEDS[:8])
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Missing init checkpoint: {init_ckpt}")

    train_pivots = (26, 32, 38)

    def ns_opp_sampler(u: int, env_i: int, rng: np.random.Generator):
        # Deterministic 50% stationary staff / 50% non-stationary deceptive opponent per update
        if (u + env_i) % 2 == 0:
            return None, None
        style = DECEPTIVE_STYLES[int(rng.integers(0, len(DECEPTIVE_STYLES)))]
        pivot = train_pivots[int(rng.integers(0, len(train_pivots)))]
        return None, ScriptedNonStationaryOpponent(style=style, pivot_turn=pivot, cadence=4)

    results = {}
    for arm_name, b_mode in (("v7_ns_recurrent", "intact"), ("v7_ns_current_only", "current_only")):
        run_dir = out_root / arm_name
        if (run_dir / "summary.json").exists():
            print(f"[v7_ns] Skipping already-completed {arm_name}", flush=True)
            results[arm_name] = json.loads((run_dir / "summary.json").read_text())
            continue
        print(f"\n[v7_ns] Launching {arm_name} (belief_mode={b_mode}, 50% staff + 50% deceptive, upd={updates})", flush=True)
        summary = train_v31(
            run_dir,
            "waypoint-turn",
            updates=updates,
            seeds_per_update=2,
            width=32,
            epochs=3,
            batch_size=128,
            lr_start=6e-5,
            lr_end=1e-5,
            ent_coef=0.0,
            pbrs_coef=0.10,
            margin_coef=0.25,
            sp_start=0.0,
            sp_end=0.0,
            minibatches_per_epoch=8,
            eval_every=eval_every,
            val_seeds=val_list,
            seed=seed,
            train_start=train_start,
            device=device,
            init_ckpt=init_ckpt,
            kl_coef_start=0.08,
            kl_coef_end=0.02,
            recurrent=True,
            belief_hidden=64,
            belief_mode=b_mode,
            belief_lr_mult=3.0,
            eval_det_val=True,
            opp_sampler=ns_opp_sampler,
            tag=arm_name,
        )
        results[arm_name] = summary
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("superstaff", "nonstationary", "all"), default="all")
    p.add_argument("--out", type=Path, default=Path("results/grand_ppo_v7"))
    p.add_argument("--search-seeds", type=int, default=8)
    p.add_argument("--updates", type=int, default=45)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    args = p.parse_args()
    if args.mode in ("superstaff", "all"):
        run_v7_superstaff_push(
            args.out,
            n_search_seeds=args.search_seeds,
            ppo_updates=args.updates,
            eval_every=args.eval_every,
            device=args.device,
        )
    if args.mode in ("nonstationary", "all"):
        run_v7_nonstationary(
            args.out,
            updates=args.updates,
            eval_every=args.eval_every,
            device=args.device,
        )
