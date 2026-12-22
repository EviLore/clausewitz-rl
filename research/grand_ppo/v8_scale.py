"""Grand ExIt v8 (Stage D): 100% Demo-Free Multi-Theater Procedural Generalization & Waterloo France Discovery.

Two strictly demonstration-free experiments solving the two open bottlenecks identified after Stage C (v7):

1. Track D1 (`multitheater`, 100% demo-free, 2 independent seeds s137 & s42):
   - Directly solves the historical-specialization vs. procedural-transfer tradeoff discovered in
     Clausewitz (`v6-137 28.1% -> v7-137g 17.2%` on unseen procedural theaters despite jumping
     `33.3% -> 43.8%` on historical maps).
   - Runs procedural ExIt search across 16 strictly disjoint procedural training theaters
     (`5101..5404`, 4 per archetype), distills jointly with v7's demo-free historical search
     buffer, and refines with 50/50 Historical + Procedural Recurrent KL-PPO (`50` updates = `600`
     games/seed), selecting `best_combined.pt` on historical `val8` + disjoint `PROC_VAL_SITES`
     (`6101..6401`). Clausewitz benchmark theaters (`7100..7499`) and `LOCKED_TEST [92001..92016]`
     are NEVER touched.

2. Track D2 (`wf_discovery`, 100% demo-free rhythmic macro-schedule discovery & neural distillation):
   - Solves the persistent `0.0%` demonstration-free Waterloo France wall (`v1`..`v7`) without
     demonstrations or hard-coded historical scripts.
   - Runs a general 4-generation evolutionary search over random 4-order-capped rhythmic public-
     waypoint schedules `(main_goal, flank_goal, main_slots, start_turn, first_rest, resume_turn,
     press_len, hold_len, rest_mode)` on disjoint training seeds `114501..114516`.
   - Harvests full every-turn `(public_obs, belief_seq, legal_orders)` trajectories from discovered
     demo-free winning Waterloo France games, mixes them with v7_s137's demo-free historical buffer,
     distills into `GrandRecurrentPlanPolicy`, and refines with firmer-KL Recurrent KL-PPO (`35` upd).

Seed allocation (100% disjoint inside [114001..114999]; LOCKED_TEST [92001..92016] sealed):
  - D1 s137 proc search: 114001..114016 | D1 s137 multi PPO: 114101..114200
  - D1 s42  proc search: 114021..114036 | D1 s42  multi PPO: 114221..114320
  - D2 WF rhythmic discovery: 114501..114516 | D2 WF PPO: 114601..114670
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .plans import MAX_ORDERS, GrandRecurrentPlanPolicy, PlanMemory, decision_state
from .v3 import JOBS, validate_seed
from .v3_bc import _pack_state, encode_staff_action
from .v3_train import _fmt_sites, evaluate_vs_staff, train_v31
from .v5_exit import distill_exit_v5, search_episode_v5
from .v8_proc import (
    PROC_TRAIN_SITES,
    PROC_VAL_SITES,
    ProcVecGrandEnv,
    assert_disjoint_proc_theaters,
    evaluate_vs_staff_sites,
)
from .vec_env import VecGrandEnv


@dataclass(frozen=True)
class RhythmicMacroSchedule:
    """General 4-order-capped public-waypoint rhythmic macro-schedule (zero historical hard-coding)."""

    main_goal_idx: int
    flank_goal_idx: int
    main_mask: int  # 8-bit subset mask of corps slots assigned to main_goal's rhythmic cycle
    start_turn: int
    first_rest: int
    resume_turn: int
    press_len: int
    hold_len: int
    rest_mode: str  # "hold" or "rally"
    flank_hold_turn: int = 12  # turn when non-main flank corps switch from march to hold
    readiness_floor: int = 0  # public own-force readiness % below which main effort holds (0=off)
    floor_only_if_owned: bool = False  # if True, readiness_floor only pauses once main_goal is owned

    def phase_action(self, turn: int) -> str:
        if turn < self.start_turn:
            return "wait"
        if turn < self.first_rest:
            return "press"
        if turn < self.resume_turn:
            return self.rest_mode
        cyc = self.press_len + self.hold_len
        pos = (turn - self.resume_turn) % cyc
        return "press" if pos < self.press_len else self.rest_mode

    @staticmethod
    def _public_readiness(obs: dict) -> float:
        """Public own-force readiness estimate (0-100) from visible own unit telemetry only."""
        side = int(obs["side"])
        own = [u for u in obs["units"] if int(u["side"]) == side]
        if not own:
            return 0.0
        committed = sum(float(u.get("men", 0.0)) for u in own)
        if committed <= 0.0:
            return 0.0
        ready = 0.0
        for u in own:
            hp = float(u.get("hp", 0.0))
            if int(u.get("i", -1)) < 0 or hp <= 0.0 or u.get("disorder") or u.get("routed"):
                continue
            men = float(u.get("men", 0.0))
            mor = float(u.get("morale", 0.0))
            fat = float(u.get("fatigue", 0.0))
            sup = 1.0 if u.get("supplied", True) else 0.65
            ready += (men * hp / 100.0) * (0.55 + 0.45 * mor / 100.0) * (1.0 - 0.35 * fat / 100.0) * sup
        return 100.0 * ready / committed

    def decide_orders(self, obs: dict, enc: dict) -> list[dict]:
        """Compute <=4 legal public-waypoint orders changing only corps whose standing order differs."""
        turn = int(obs["turn"])
        phase = self.phase_action(turn)
        if phase == "wait" or not obs["goals"] or not enc["corps"]:
            return []

        goals = obs["goals"]
        side = int(obs["side"])
        main_g = goals[self.main_goal_idx % len(goals)]
        flank_g = goals[self.flank_goal_idx % len(goals)]
        g_main = int(main_g["i"])
        g_flank = int(flank_g["i"])
        owns_main = int(main_g.get("owner", -1)) == side

        if self.readiness_floor > 0 and (not self.floor_only_if_owned or owns_main):
            if self._public_readiness(obs) <= float(self.readiness_floor):
                phase = "hold"

        slots = sorted(enc["corps"].keys())
        orders: list[dict] = []
        for slot in slots:
            if obs["corps"][slot].get("pending"):
                continue
            info = enc["corps"][slot]
            cid = int(info["corps_id"])
            valid_cells = set(int(x) for x in info["valid_cells"])
            cur = obs["corps"][slot].get("order") or {}
            cur_mode = cur.get("mode", "")
            cur_tgt = int(cur.get("target", -1))

            in_main = bool((self.main_mask >> slot) & 1)
            if in_main:
                if phase == "press":
                    desired_mode = "press" if g_main in valid_cells else "hold"
                    desired_tgt = g_main if desired_mode == "press" else -1
                else:
                    desired_mode = phase
                    desired_tgt = -1
            else:
                if turn < self.flank_hold_turn and g_flank in valid_cells:
                    desired_mode = "march"
                    desired_tgt = g_flank
                else:
                    desired_mode = "hold"
                    desired_tgt = -1

            same_order = (
                cur_mode == desired_mode
                if desired_mode in ("hold", "rally", "reserve")
                else (cur_mode == desired_mode and cur_tgt == desired_tgt)
            )
            if not same_order:
                o = {"c": cid, "mode": desired_mode}
                if desired_mode not in ("hold", "rally", "reserve"):
                    o["target"] = desired_tgt
                orders.append(o)
                if len(orders) >= MAX_ORDERS:
                    break
        return orders


def random_schedule(
    rng: np.random.Generator,
    n_goals: int = 5,
    *,
    enemy_goals: tuple[int, ...] | None = None,
    owned_goals: tuple[int, ...] | None = None,
    n_corps: int = 8,
) -> RhythmicMacroSchedule:
    e_pool = list(enemy_goals) if enemy_goals else list(range(n_goals))
    o_pool = list(owned_goals) if owned_goals else list(range(n_goals))
    g1 = int(e_pool[int(rng.integers(0, len(e_pool)))])
    if owned_goals and rng.random() < 0.85:
        g2 = int(o_pool[int(rng.integers(0, len(o_pool)))])
    else:
        g2 = int(rng.integers(0, n_goals))
    # Balanced main-effort split (preferring 2-3 corps so flank & reserve are not stripped bare)
    k_opts = [1, 2, 2, 2, 3, 3, 4]
    k = min(n_corps, int(k_opts[int(rng.integers(0, len(k_opts)))]))
    picks = rng.choice(n_corps, size=k, replace=False)
    mask = 0
    for b in picks:
        mask |= 1 << int(b)
    first_rest = int(rng.integers(7, 18))
    resume = int(first_rest + rng.integers(8, 22))
    flank_hold = int(rng.integers(6, 16))
    floor_choices = (0, 56, 64, 70, 74, 78, 82)
    r_floor = int(floor_choices[int(rng.integers(0, len(floor_choices)))])
    return RhythmicMacroSchedule(
        main_goal_idx=g1,
        flank_goal_idx=g2,
        main_mask=mask,
        start_turn=1 if rng.random() < 0.7 else int(rng.integers(1, 4)),
        first_rest=first_rest,
        resume_turn=resume,
        press_len=int(rng.integers(3, 9)),
        hold_len=int(rng.integers(2, 7)),
        rest_mode="hold" if float(rng.random()) < 0.9 else "rally",
        flank_hold_turn=flank_hold,
        readiness_floor=r_floor,
        floor_only_if_owned=bool(rng.random() < 0.65),
    )


def mutate_schedule(
    base: RhythmicMacroSchedule,
    rng: np.random.Generator,
    n_goals: int = 5,
    *,
    enemy_goals: tuple[int, ...] | None = None,
    owned_goals: tuple[int, ...] | None = None,
    n_corps: int = 8,
) -> RhythmicMacroSchedule:
    e_pool = list(enemy_goals) if enemy_goals else list(range(n_goals))
    o_pool = list(owned_goals) if owned_goals else list(range(n_goals))
    g1 = int(e_pool[int(rng.integers(0, len(e_pool)))]) if rng.random() < 0.2 else base.main_goal_idx
    if rng.random() < 0.15:
        g2 = int(o_pool[int(rng.integers(0, len(o_pool)))]) if (owned_goals and rng.random() < 0.85) else int(rng.integers(0, n_goals))
    else:
        g2 = base.flank_goal_idx
    mask = base.main_mask
    if rng.random() < 0.55:
        on = [b for b in range(n_corps) if (mask >> b) & 1]
        off = [b for b in range(n_corps) if not ((mask >> b) & 1)]
        if on and off and rng.random() < 0.5:
            # Swap 1 active corps with 1 inactive corps (preserves force split size)
            b_out = int(on[int(rng.integers(0, len(on)))])
            b_in = int(off[int(rng.integers(0, len(off)))])
            mask = (mask ^ (1 << b_out)) | (1 << b_in)
        else:
            mask ^= 1 << int(rng.integers(0, n_corps))
        if mask == 0:
            mask = 1 << int(rng.integers(0, n_corps))
    st = int(np.clip(base.start_turn + int(rng.integers(-1, 2)), 1, 4)) if rng.random() < 0.25 else base.start_turn
    fr = int(np.clip(base.first_rest + int(rng.integers(-3, 4)), 6, 22)) if rng.random() < 0.5 else base.first_rest
    gap = max(6, base.resume_turn - base.first_rest)
    if rng.random() < 0.5:
        gap = int(np.clip(gap + int(rng.integers(-4, 5)), 6, 26))
    res = fr + gap
    pl = int(np.clip(base.press_len + int(rng.integers(-2, 3)), 2, 10)) if rng.random() < 0.5 else base.press_len
    hl = int(np.clip(base.hold_len + int(rng.integers(-2, 3)), 2, 8)) if rng.random() < 0.5 else base.hold_len
    rm = ("rally" if base.rest_mode == "hold" else "hold") if rng.random() < 0.1 else base.rest_mode
    fh = int(np.clip(base.flank_hold_turn + int(rng.integers(-3, 4)), 5, 20)) if rng.random() < 0.4 else base.flank_hold_turn
    if rng.random() < 0.35:
        rf = 0 if rng.random() < 0.2 else int(np.clip((base.readiness_floor or 70) + int(rng.integers(-6, 7)), 48, 86))
    else:
        rf = base.readiness_floor
    fo = (not base.floor_only_if_owned) if rng.random() < 0.2 else base.floor_only_if_owned
    return RhythmicMacroSchedule(g1, g2, mask, st, fr, res, pl, hl, rm, fh, rf, fo)


def eval_schedules_parallel(
    vec: VecGrandEnv,
    schedules: list[RhythmicMacroSchedule],
    seeds: list[int],
    *,
    site: str = "waterloo",
    side: int = 0,
) -> tuple[list[dict], int, int]:
    """Evaluate a list of rhythmic schedules across `seeds` in parallel on CPU Node workers."""
    tasks = [(si, sd) for si in range(len(schedules)) for sd in seeds]
    per_sched: list[list[dict]] = [[] for _ in schedules]
    total_sims = 0
    total_turns = 0

    for start in range(0, len(tasks), vec.n_envs):
        batch = tasks[start : start + vec.n_envs]
        b_n = len(batch)
        sites = [site] * vec.n_envs
        b_seeds = [sd for _, sd in batch] + [batch[0][1]] * (vec.n_envs - b_n)
        sides = [side] * vec.n_envs
        encs, _ = vec.reset_all(sites, b_seeds, sides)
        live = list(range(b_n))
        while live:
            futs = [
                (i, vec._pool.submit(vec._step_one, i, schedules[batch[i][0]].decide_orders(vec.slots[i].obs, encs[i]), "staff"))
                for i in live
            ]
            total_turns += len(live)
            next_live = []
            for i, fut in futs:
                sr = fut.result()
                if sr["done"]:
                    per_sched[batch[i][0]].append(sr["info"])
                    total_sims += 1
                else:
                    encs[i] = sr["enc"]
                    next_live.append(i)
            live = next_live

    summaries = []
    for rows in per_sched:
        wins = sum(1 for r in rows if r["reward"] > 0 and not r["collapsed"])
        draws = sum(1 for r in rows if r["reward"] == 0 and not r["collapsed"])
        score = float(np.mean([(r["reward"] + 1.0) / 2.0 for r in rows]))
        margin = float(np.mean([r["margin"] for r in rows]))
        coll = float(np.mean([1.0 if r["collapsed"] else 0.0 for r in rows]))
        # Survival-first fitness strongly favoring clean wins, then survival, then margin
        fit = 10.0 * score - 2.0 * coll + 0.15 * margin
        summaries.append(
            {
                "games": len(rows),
                "wins": wins,
                "draws": draws,
                "score": round(score, 4),
                "margin": round(margin, 2),
                "collapsed": round(coll, 4),
                "fit": round(fit, 4),
            }
        )
    return summaries, total_sims, total_turns


def harvest_schedule_trajectories(
    vec: VecGrandEnv,
    schedule: RhythmicMacroSchedule,
    seeds: list[int],
    *,
    site: str = "waterloo",
    side: int = 0,
    quiet_stop_stride: int = 4,
    weight_boost: float = 5.0,
) -> tuple[list[dict], dict]:
    """Replay a discovered schedule on training seeds and collect winning public-observation examples."""
    examples: list[dict] = []
    wins = draws = 0
    margins: list[float] = []
    for sd in seeds:
        validate_seed(sd, training=True)
        enc, _ = vec.reset_one(0, site, sd, side)
        mem = PlanMemory()
        raw_steps: list[dict] = []
        done = False
        while not done:
            obs = vec.slots[0].obs
            turn = int(obs["turn"])
            hist = mem.observe(obs, enc)
            b_seq, b_len = mem.belief_window(mode="intact")
            state = decision_state(obs, enc, hist, True, belief_seq=b_seq, belief_len=b_len)
            orders = schedule.decide_orders(obs, enc)
            if orders:
                act = encode_staff_action(obs, enc, orders, state, dur_idx=0)
                raw_steps.append({"turn": turn, "state": state, "actions": act, "has_orders": True})
            elif turn % quiet_stop_stride == 0:
                act = np.zeros(3 * MAX_ORDERS + 1, dtype=np.int64)
                raw_steps.append({"turn": turn, "state": state, "actions": act, "has_orders": False})
            sr = vec._step_one(0, orders, "staff")
            done = sr["done"]
            if not done:
                enc = sr["enc"]
            else:
                info = sr["info"]

        rew = float(info["reward"])
        margin = float(info["margin"])
        coll = bool(info["collapsed"])
        margins.append(margin)
        if rew > 0.0 and not coll:
            wins += 1
            ep_w = weight_boost * (1.0 + 0.05 * float(np.clip(margin, 0.0, 8.0)))
        elif rew == 0.0 and not coll:
            draws += 1
            ep_w = 1.5
        else:
            ep_w = 0.0

        if ep_w > 0.0:
            for st in raw_steps:
                open_boost = 1.5 if int(st["turn"]) <= 4 and bool(st["has_orders"]) else 1.0
                examples.append(
                    {
                        "state": _pack_state(st["state"]),
                        "actions": st["actions"],
                        "ret": rew,
                        "margin": margin / 8.0,
                        "collapse": float(coll),
                        "weight": float(ep_w * open_boost),
                        "has_orders": bool(st["has_orders"]),
                        "turn": int(st["turn"]),
                        "site": site,
                        "side": side,
                        "iter": 1,
                    }
                )
    meta = {
        "games": len(seeds),
        "wins": wins,
        "draws": draws,
        "win_rate": round((wins + 0.5 * draws) / max(1, len(seeds)), 4),
        "mean_margin": round(float(np.mean(margins)), 2),
        "examples": len(examples),
    }
    return examples, meta


def run_v8_multitheater(
    out_root: Path = Path("results/grand_ppo_v8"),
    *,
    seeds: tuple[int, ...] = (137, 42),
    ppo_updates: int = 50,
    eval_every: int = 10,
    pop_size: int = 20,
    n_workers: int = 12,
    device: str = "mps",
) -> dict:
    """Track D1 (100% demo-free): Multi-Theater Procedural + Historical ExIt + Recurrent KL-PPO."""
    assert_disjoint_proc_theaters()
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    val_list = list(DEV_EVAL_SEEDS[:8])
    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")

    seed_blocks = {
        137: (
            Path("results/grand_ppo_v7/v7_s137_recurrent/ppo_refine/best_val.pt"),
            Path("results/grand_ppo_v7/v7_s137_recurrent/search_buffer.pt"),
            114001,
            114101,
        ),
        42: (
            Path("results/grand_ppo_v7/v7_s42_recurrent/ppo_refine/best_val.pt"),
            Path("results/grand_ppo_v7/v7_s42_recurrent/search_buffer.pt"),
            114021,
            114221,
        ),
    }

    all_search: list[int] = []
    all_ppo: list[int] = []
    for sd in seeds:
        init_ckpt, hist_buf, s_start, p_start = seed_blocks[sd]
        if not init_ckpt.is_file():
            raise FileNotFoundError(f"Missing v7 demo-free checkpoint: {init_ckpt}")
        if not hist_buf.is_file():
            raise FileNotFoundError(f"Missing v7 demo-free historical search buffer: {hist_buf}")
        all_search.extend(range(s_start, s_start + len(PROC_TRAIN_SITES)))
        all_ppo.extend(range(p_start, p_start + ppo_updates * 2))
    for s in all_search + all_ppo:
        validate_seed(s, training=True)
    assert_disjoint_panels(
        v8_proc_search=all_search,
        v8_multi_ppo=all_ppo,
        v8_val=val_list,
        locked_test=LOCKED_TEST_SEEDS,
    )

    out: dict[str, dict] = {}
    for sd in seeds:
        init_ckpt, hist_buf_path, s_start, p_start = seed_blocks[sd]
        seed_dir = out_root / f"v8_multi_s{sd}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        blob = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        init_sha = hashlib.sha256(init_ckpt.read_bytes()).hexdigest()
        width = int(blob["config"]["width"])
        b_hidden = int(blob["config"].get("belief_hidden") or 64)

        buf_path = seed_dir / "proc_search_buffer.pt"
        meta_path = seed_dir / "proc_search_meta.json"
        if buf_path.exists() and meta_path.exists():
            proc_examples = torch.load(buf_path, map_location="cpu", weights_only=False)
            search_meta = json.loads(meta_path.read_text())
            print(
                f"[v8_multi_s{sd}] Loaded cached proc search buffer ({len(proc_examples)} ex, score={search_meta['search_score']:.4f})",
                flush=True,
            )
        else:
            t0 = time.monotonic()
            search_pol = GrandRecurrentPlanPolicy(width=width, belief_hidden=b_hidden).eval()
            search_pol.load_state_dict(blob["model"])
            rng = np.random.default_rng(sd * 10007 + 19)
            proc_examples = []
            fallbacks: dict[str, list[tuple[float, list[dict]]]] = {}
            cum_sims = cum_sim_turns = 0
            scores: list[float] = []
            wins = draws = 0
            with ProcVecGrandEnv(n_workers) as vec:
                for idx_t, site in enumerate(PROC_TRAIN_SITES):
                    gsd = s_start + idx_t
                    for side in (0, 1):
                        ex, st, fb = search_episode_v5(
                            vec,
                            site,
                            gsd,
                            side,
                            policy=search_pol,
                            rng=rng,
                            pop_size=pop_size,
                            quiet_stop_stride=4,
                            policy_seed=sd * 37 + idx_t,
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
                            proc_examples.extend(ex)
                        elif fb:
                            for row in fb:
                                row["iter"] = 1
                            fallbacks.setdefault(site, []).append((float(st["margin"]), fb))
            for site, fbs in fallbacks.items():
                if not any(r["site"] == site for r in proc_examples) and fbs:
                    fbs.sort(key=lambda t: t[0], reverse=True)
                    proc_examples.extend(fbs[0][1])
            search_meta = {
                "is_imitation_control": False,
                "init_ckpt": str(init_ckpt),
                "init_weights_sha256": init_sha,
                "proc_train_sites": list(PROC_TRAIN_SITES),
                "search_seeds": [s_start, s_start + len(PROC_TRAIN_SITES) - 1],
                "cum_searched_games": len(scores),
                "wins": wins,
                "draws": draws,
                "search_score": round(float(np.mean(scores)), 4),
                "cum_sims": cum_sims,
                "cum_sim_turns": cum_sim_turns,
                "buffer_size": len(proc_examples),
                "search_seconds": round(time.monotonic() - t0, 2),
            }
            torch.save(proc_examples, buf_path)
            meta_path.write_text(json.dumps(search_meta, indent=2, allow_nan=False) + "\n")
            print(
                f"[v8_multi_s{sd}] PROC SEARCH DONE in {search_meta['search_seconds']/60:.1f}m | "
                f"score={search_meta['search_score']:.4f} ({wins}W/{draws}D/{len(scores)}g) | "
                f"buf={len(proc_examples)} sims={cum_sims:,}",
                flush=True,
            )

        dist_ckpt = seed_dir / "distilled.pt"
        if not dist_ckpt.exists():
            hist_examples = torch.load(hist_buf_path, map_location="cpu", weights_only=False)
            # Balance historical and procedural demo-free examples cleanly
            merged = list(hist_examples) + list(proc_examples)
            torch.manual_seed(sd)
            model = GrandRecurrentPlanPolicy(width=width, belief_hidden=b_hidden).to(dev)
            model.load_state_dict(blob["model"])
            ref = copy.deepcopy(model).to(dev).eval()
            for p in ref.parameters():
                p.requires_grad_(False)
            d_hist = distill_exit_v5(
                model,
                merged,
                current_iter=1,
                recency_decay=1.0,
                stop_weight_cap=1.40,
                iter_ref_model=ref,
                iter_kl_coef=0.12,
                epochs=10,
                min_opt_steps=200,
                lr=2.0e-4,
                weight_decay=1e-3,
                seed=sd + 41,
            )
            with ProcVecGrandEnv(n_workers) as vec:
                ev_s = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False, belief_mode="intact")
                ev_d = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode="intact")
                ev_p = evaluate_vs_staff_sites(model, "waypoint-turn", PROC_VAL_SITES, [82001, 82002], deterministic=False, belief_mode="intact", vec=vec)
            cfg = {
                "tag": f"v8_multi_s{sd}_dist",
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
                    {
                        "config": cfg,
                        "search_meta": search_meta,
                        "hist_examples": len(hist_examples),
                        "proc_examples": len(proc_examples),
                        "distill_history": d_hist,
                        "val_stoch": ev_s,
                        "val_det": ev_d,
                        "proc_val_stoch": {k: v for k, v in ev_p.items() if k != "per_game"},
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            print(
                f"[v8_multi_s{sd}] DISTILLED nll={d_hist[-1]['nll']:.3f} kl={d_hist[-1]['kl_loss']:.3f} | "
                f"hist_st={ev_s['score']:.4f} hist_dt={ev_d['score']:.4f} | proc_val={ev_p['score']:.4f}",
                flush=True,
            )

        ppo_dir = seed_dir / "ppo_refine"
        if (ppo_dir / "summary.json").exists():
            ppo_sum = json.loads((ppo_dir / "summary.json").read_text())
        else:
            # 50% Historical (6 jobs on u_seeds[0]) + 50% Procedural (3 random proc sites x 2 seats on u_seeds[1])
            def multi_job_sampler(u: int, u_seeds: list[int], rng: np.random.Generator):
                jobs = [(site, u_seeds[0], side) for site, side in JOBS]
                picks = rng.choice(len(PROC_TRAIN_SITES), size=3, replace=False)
                for idx_p in picks:
                    psite = PROC_TRAIN_SITES[int(idx_p)]
                    jobs.append((psite, u_seeds[1], 0))
                    jobs.append((psite, u_seeds[1], 1))
                return jobs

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
                kl_coef_start=0.08,
                kl_coef_end=0.02,
                recurrent=True,
                belief_hidden=b_hidden,
                belief_mode="intact",
                belief_lr_mult=2.0,
                eval_det_val=True,
                job_sampler=multi_job_sampler,
                vec_factory=ProcVecGrandEnv,
                proc_val_sites=PROC_VAL_SITES,
                proc_val_seeds=(82001, 82002),
                tag=f"v8_multi_s{sd}",
            )
        out[f"v8_multi_s{sd}"] = {"search_meta": search_meta, "ppo_summary": ppo_sum}
    return out


def run_v8_wf_discovery(
    out_root: Path = Path("results/grand_ppo_v8"),
    *,
    init_ckpt: Path = Path("results/grand_ppo_v7/v7_s137_recurrent/ppo_refine/best_val.pt"),
    hist_buf_path: Path = Path("results/grand_ppo_v7/v7_s137_recurrent/search_buffer.pt"),
    generations: int = 8,
    pop_size: int = 48,
    ppo_updates: int = 35,
    eval_every: int = 10,
    n_workers: int = 12,
    device: str = "mps",
) -> dict:
    """Track D2 (100% demo-free): Evolutionary rhythmic macro-schedule discovery & Waterloo France distillation."""
    out_root = Path(out_root)
    run_dir = out_root / "v8_wf_discovery"
    run_dir.mkdir(parents=True, exist_ok=True)
    val_list = list(DEV_EVAL_SEEDS[:8])
    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")

    disc_seeds = list(range(114501, 114517))
    ppo_start = 114601
    ppo_seeds = list(range(ppo_start, ppo_start + ppo_updates * 2))
    for s in disc_seeds + ppo_seeds:
        validate_seed(s, training=True)
    assert_disjoint_panels(
        v8_wf_disc=disc_seeds,
        v8_wf_ppo=ppo_seeds,
        v8_val=val_list,
        locked_test=LOCKED_TEST_SEEDS,
    )

    blob = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    init_sha = hashlib.sha256(init_ckpt.read_bytes()).hexdigest()
    width = int(blob["config"]["width"])
    b_hidden = int(blob["config"].get("belief_hidden") or 64)

    wf_buf_path = run_dir / "wf_discovery_buffer.pt"
    wf_meta_path = run_dir / "wf_discovery_meta.json"
    if wf_buf_path.exists() and wf_meta_path.exists():
        wf_examples = torch.load(wf_buf_path, map_location="cpu", weights_only=False)
        disc_meta = json.loads(wf_meta_path.read_text())
        print(f"[v8_wf] Loaded cached WF discovery buffer ({len(wf_examples)} ex, win_rate={disc_meta['harvest']['win_rate']:.3f})", flush=True)
    else:
        t0 = time.monotonic()
        rng = np.random.default_rng(20261221)
        screen_seeds = disc_seeds[:4]
        cum_sims = cum_turns = 0
        gen_logs = []
        best_sched = None
        best_fit = -1e9
        with VecGrandEnv(n_workers) as vec:
            # Map-agnostic Turn-0 public inspection: partition objectives into enemy vs owned anchors
            enc0, _ = vec.reset_one(0, "waterloo", screen_seeds[0], 0)
            obs0 = vec.slots[0].obs
            n_goals = len(obs0["goals"])
            n_corps = len(enc0["corps"])
            enemy_goals = tuple(i for i, g in enumerate(obs0["goals"]) if int(g.get("owner", -1)) != 0)
            owned_goals = tuple(i for i, g in enumerate(obs0["goals"]) if int(g.get("owner", -1)) == 0)
            pop = [
                random_schedule(rng, n_goals=n_goals, enemy_goals=enemy_goals, owned_goals=owned_goals, n_corps=n_corps)
                for _ in range(pop_size)
            ]
            best_sched = pop[0]
            for g in range(1, generations + 1):
                sums, sims, turns = eval_schedules_parallel(vec, pop, screen_seeds, site="waterloo", side=0)
                cum_sims += sims
                cum_turns += turns
                ranked = sorted(range(len(pop)), key=lambda i: sums[i]["fit"], reverse=True)
                top_i = ranked[0]
                if sums[top_i]["fit"] > best_fit:
                    best_fit = sums[top_i]["fit"]
                    best_sched = pop[top_i]
                gen_logs.append({"gen": g, "top": sums[top_i], "schedule": asdict(pop[top_i])})
                print(
                    f"[v8_wf] gen={g}/{generations} top score={sums[top_i]['score']:.3f} ({sums[top_i]['wins']}W/{sums[top_i]['draws']}D) "
                    f"m={sums[top_i]['margin']:+.2f} coll={sums[top_i]['collapsed']:.2f} sched={asdict(pop[top_i])}",
                    flush=True,
                )
                # Diverse elite selection (cap 2 per (main_goal, main_mask) to prevent local-optimum collapse)
                elites: list[RhythmicMacroSchedule] = []
                bucket_cnt: dict[tuple[int, int], int] = {}
                for idx in ranked:
                    sc = pop[idx]
                    bk = (sc.main_goal_idx, sc.main_mask)
                    if bucket_cnt.get(bk, 0) < 2:
                        elites.append(sc)
                        bucket_cnt[bk] = bucket_cnt.get(bk, 0) + 1
                    if len(elites) >= 8:
                        break
                next_pop = list(elites[:6])
                while len(next_pop) < pop_size - 8:
                    parent = elites[int(rng.integers(0, len(elites)))]
                    next_pop.append(
                        mutate_schedule(
                            parent, rng, n_goals=n_goals, enemy_goals=enemy_goals, owned_goals=owned_goals, n_corps=n_corps
                        )
                    )
                while len(next_pop) < pop_size:
                    next_pop.append(
                        random_schedule(rng, n_goals=n_goals, enemy_goals=enemy_goals, owned_goals=owned_goals, n_corps=n_corps)
                    )
                pop = next_pop

            # Confirm top 4 unique elites across all 16 training seeds (114501..114516)
            top_elites = list(dict.fromkeys(elites[:4]))
            c_sums, c_sims, c_turns = eval_schedules_parallel(vec, top_elites, disc_seeds, site="waterloo", side=0)
            cum_sims += c_sims
            cum_turns += c_turns
            best_c = int(np.argmax([s["fit"] for s in c_sums]))
            best_sched = top_elites[best_c]
            wf_examples, h_meta = harvest_schedule_trajectories(
                vec, best_sched, disc_seeds, site="waterloo", side=0, quiet_stop_stride=3, weight_boost=6.0
            )

        disc_meta = {
            "is_imitation_control": False,
            "init_ckpt": str(init_ckpt),
            "init_weights_sha256": init_sha,
            "discovery_seeds": [disc_seeds[0], disc_seeds[-1]],
            "cum_sims": cum_sims,
            "cum_sim_turns": cum_turns,
            "best_schedule": asdict(best_sched),
            "confirm_16g": c_sums[best_c],
            "harvest": h_meta,
            "gen_logs": gen_logs,
            "search_seconds": round(time.monotonic() - t0, 2),
        }
        torch.save(wf_examples, wf_buf_path)
        wf_meta_path.write_text(json.dumps(disc_meta, indent=2, allow_nan=False) + "\n")
        print(
            f"[v8_wf] DISCOVERY DONE in {disc_meta['search_seconds']:.1f}s | 16g={h_meta['win_rate']:.3f} "
            f"({h_meta['wins']}W/{h_meta['draws']}D, m={h_meta['mean_margin']:+.2f}) | ex={len(wf_examples)} sims={cum_sims:,}",
            flush=True,
        )

    dist_ckpt = run_dir / "distilled.pt"
    if not dist_ckpt.exists():
        hist_examples = torch.load(hist_buf_path, map_location="cpu", weights_only=False)
        # Replace any low-value Waterloo France fallbacks in hist_examples with discovered WF wins
        other5 = [r for r in hist_examples if not (r["site"] == "waterloo" and r["side"] == 0)]
        merged = other5 + list(wf_examples)
        torch.manual_seed(137)
        model = GrandRecurrentPlanPolicy(width=width, belief_hidden=b_hidden).to(dev)
        model.load_state_dict(blob["model"])
        ref = copy.deepcopy(model).to(dev).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        d_hist = distill_exit_v5(
            model,
            merged,
            current_iter=1,
            recency_decay=1.0,
            stop_weight_cap=1.40,
            iter_ref_model=ref,
            iter_kl_coef=0.10,
            epochs=14,
            min_opt_steps=260,
            lr=2.5e-4,
            weight_decay=1e-3,
            seed=179,
        )
        with VecGrandEnv(n_workers) as vec:
            ev_s = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False, belief_mode="intact")
            ev_d = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode="intact")
        cfg = {
            "tag": "v8_wf_dist",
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
        (run_dir / "distill_summary.json").write_text(
            json.dumps(
                {
                    "config": cfg,
                    "discovery_meta": disc_meta,
                    "other5_examples": len(other5),
                    "wf_examples": len(wf_examples),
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
            f"[v8_wf] DISTILLED nll={d_hist[-1]['nll']:.3f} kl={d_hist[-1]['kl_loss']:.3f} | "
            f"val_st={ev_s['score']:.4f} ({_fmt_sites(ev_s, per_side=True)}) | "
            f"val_dt={ev_d['score']:.4f} ({_fmt_sites(ev_d, per_side=True)})",
            flush=True,
        )

    ppo_dir = run_dir / "ppo_refine"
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
            seed=137,
            train_start=ppo_start,
            device=device,
            init_ckpt=dist_ckpt,
            kl_coef_start=0.10,
            kl_coef_end=0.03,
            recurrent=True,
            belief_hidden=b_hidden,
            belief_mode="intact",
            belief_lr_mult=2.0,
            eval_det_val=True,
            tag="v8_wf_ppo",
        )
    return {"discovery_meta": disc_meta, "ppo_summary": ppo_sum}


def run_v8_wf_dagger(
    out_root: Path = Path("results/grand_ppo_v8"),
    *,
    init_ckpt: Path = Path("results/grand_ppo_v7/v7_s137_recurrent/ppo_refine/best_val.pt"),
    hist_buf_path: Path = Path("results/grand_ppo_v7/v7_s137_recurrent/search_buffer.pt"),
    n_workers: int = 12,
    device: str = "mps",
) -> dict:
    """Track D2b (100% demo-free): Every-turn DAgger distillation of the discovered WF rhythmic schedule."""
    out_root = Path(out_root)
    disc_dir = out_root / "v8_wf_discovery"
    run_dir = out_root / "v8_wf_dagger"
    run_dir.mkdir(parents=True, exist_ok=True)
    val_list = list(DEV_EVAL_SEEDS[:8])
    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")

    meta = json.loads((disc_dir / "wf_discovery_meta.json").read_text())
    sched = RhythmicMacroSchedule(**meta["best_schedule"])

    dagger_seeds = list(range(114501, 114533))  # 32 strictly disjoint training seeds
    for s in dagger_seeds:
        validate_seed(s, training=True)
    assert_disjoint_panels(v8_wf_dagger=dagger_seeds, v8_val=val_list, locked_test=LOCKED_TEST_SEEDS)

    blob = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    init_sha = hashlib.sha256(init_ckpt.read_bytes()).hexdigest()
    width = int(blob["config"]["width"])
    b_hidden = int(blob["config"].get("belief_hidden") or 64)

    hist_examples = torch.load(hist_buf_path, map_location="cpu", weights_only=False)
    other5 = [r for r in hist_examples if not (r["site"] == "waterloo" and r["side"] == 0)]

    t0 = time.monotonic()
    # Round 1: Every-turn (quiet_stop_stride=1) harvest from discovered demo-free schedule on 32 train seeds
    with VecGrandEnv(n_workers) as vec:
        r1_wf, r1_meta = harvest_schedule_trajectories(
            vec, sched, dagger_seeds, site="waterloo", side=0, quiet_stop_stride=1, weight_boost=3.0
        )
    for row in r1_wf:
        row["kl_mask"] = 0.0
    print(
        f"[v8_wf_dagger] R1 harvest: {r1_meta['wins']}W/{r1_meta['draws']}D/{r1_meta['games']}g "
        f"({r1_meta['win_rate']:.3f}, m={r1_meta['mean_margin']:+.2f}) | ex={len(r1_wf)}",
        flush=True,
    )

    torch.manual_seed(137)
    model = GrandRecurrentPlanPolicy(width=width, belief_hidden=b_hidden).to(dev)
    model.load_state_dict(blob["model"])
    ref = copy.deepcopy(model).to(dev).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    d_r1 = distill_exit_v5(
        model,
        other5 + r1_wf,
        current_iter=1,
        recency_decay=1.0,
        stop_weight_cap=1.0,
        iter_ref_model=ref,
        iter_kl_coef=0.10,
        epochs=18,
        min_opt_steps=400,
        lr=3.0e-4,
        weight_decay=1e-3,
        seed=181,
    )
    with VecGrandEnv(n_workers) as vec:
        ev1_s = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False, belief_mode="intact")
        ev1_d = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode="intact")
    print(
        f"[v8_wf_dagger] R1 DISTILL nll={d_r1[-1]['nll']:.3f} | "
        f"val_st={ev1_s['score']:.4f} ({_fmt_sites(ev1_s, per_side=True)}) | "
        f"val_dt={ev1_d['score']:.4f} ({_fmt_sites(ev1_d, per_side=True)})",
        flush=True,
    )
    cfg = {
        "tag": "v8_wf_dagger_r1",
        "arm": "waypoint-turn",
        "width": width,
        "recurrent": True,
        "belief_hidden": b_hidden,
        "belief_mode": "intact",
        "is_imitation_control": False,
        "init_ckpt": str(init_ckpt),
        "init_weights_sha256": init_sha,
    }
    torch.save({"config": cfg, "model": model.state_dict()}, run_dir / "dagger_r1.pt")

    # Round 2: On-policy DAgger — roll out student on 32 training seeds, query demo-free schedule at every visited state
    greedy_fn = lambda logits, slot, factor: logits.argmax(-1)
    cpu_m = copy.deepcopy(model).to("cpu").eval()
    r2_wf: list[dict] = []
    with VecGrandEnv(n_workers) as vec:
        for sd in dagger_seeds:
            enc, _ = vec.reset_one(0, "waterloo", sd, 0)
            mem = PlanMemory()
            done = False
            while not done:
                obs = vec.slots[0].obs
                turn = int(obs["turn"])
                hist = mem.observe(obs, enc)
                b_seq, b_len = mem.belief_window(mode="intact")
                st = decision_state(obs, enc, hist, True, belief_seq=b_seq, belief_len=b_len)
                # Label every visited state with the discovered demo-free schedule
                expert_orders = sched.decide_orders(obs, enc)
                if expert_orders:
                    act = encode_staff_action(obs, enc, expert_orders, st, dur_idx=0)
                    has_ord = True
                else:
                    act = np.zeros(3 * MAX_ORDERS + 1, dtype=np.int64)
                    has_ord = False
                r2_wf.append(
                    {
                        "state": _pack_state(st),
                        "actions": act,
                        "ret": 1.0,
                        "margin": 0.25,
                        "collapse": 0.0,
                        "weight": float(4.5 if has_ord else 2.5),
                        "kl_mask": 0.0,
                        "has_orders": has_ord,
                        "turn": turn,
                        "site": "waterloo",
                        "side": 0,
                        "iter": 2,
                    }
                )
                # Step student (mixture beta=0.35 schedule / 0.65 student for stable DAgger coverage)
                with torch.no_grad():
                    from .plans import batch_states

                    out = cpu_m(batch_states([st], torch.device("cpu")), persistent=False, sample=greedy_fn)
                a = out["actions"][0].tolist()
                stu_orders = []
                for k in range(MAX_ORDERS):
                    s_tok = a[3 * k]
                    if s_tok == 0:
                        break
                    slot = s_tok - 1
                    m_name = obs["modes"][a[3 * k + 1]]
                    o = {"c": enc["corps"][slot]["corps_id"], "mode": m_name}
                    if m_name not in ("hold", "rally", "reserve"):
                        o["target"] = a[3 * k + 2]
                    stu_orders.append(o)
                exec_orders = expert_orders if (turn <= 2) else stu_orders
                sr = vec._step_one(0, exec_orders, "staff")
                done = sr["done"]
                if not done:
                    enc = sr["enc"]

    d_r2 = distill_exit_v5(
        model,
        other5 + r1_wf + r2_wf,
        current_iter=2,
        recency_decay=1.0,
        stop_weight_cap=1.0,
        iter_ref_model=ref,
        iter_kl_coef=0.10,
        epochs=18,
        min_opt_steps=450,
        lr=2.5e-4,
        weight_decay=1e-3,
        seed=182,
    )
    with VecGrandEnv(n_workers) as vec:
        ev2_s = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False, belief_mode="intact")
        ev2_d = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode="intact")
    print(
        f"[v8_wf_dagger] R2 DAGGER nll={d_r2[-1]['nll']:.3f} (r2_ex={len(r2_wf)}) | "
        f"val_st={ev2_s['score']:.4f} ({_fmt_sites(ev2_s, per_side=True)}) | "
        f"val_dt={ev2_d['score']:.4f} ({_fmt_sites(ev2_d, per_side=True)})",
        flush=True,
    )
    cfg2 = {**cfg, "tag": "v8_wf_dagger_r2"}
    torch.save({"config": cfg2, "model": model.state_dict()}, run_dir / "dagger_r2.pt")
    summary = {
        "config": cfg2,
        "dagger_seeds": [dagger_seeds[0], dagger_seeds[-1]],
        "r1_meta": r1_meta,
        "r2_examples": len(r2_wf),
        "r1_val_stoch": ev1_s,
        "r1_val_det": ev1_d,
        "r2_val_stoch": ev2_s,
        "r2_val_det": ev2_d,
        "seconds": round(time.monotonic() - t0, 2),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def run_v8_multitheater_exit_iter2(
    out_root: Path = Path("results/grand_ppo_v8"),
    *,
    seeds: tuple[int, ...] = (137, 42),
    pop_size: int = 20,
    n_workers: int = 12,
    device: str = "mps",
) -> dict:
    """Track D1b (100% demo-free): Pure Iter-2 Multi-Theater ExIt (50/50 balanced hist+proc distillation, zero destructive online proc PPO)."""
    assert_disjoint_proc_theaters()
    out_root = Path(out_root)
    val_list = list(DEV_EVAL_SEEDS[:8])
    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")

    cfg_map = {
        137: (
            Path("results/grand_ppo_v7/v7_s137_recurrent/search_buffer.pt"),
            114041,
        ),
        42: (
            Path("results/grand_ppo_v7/v7_s42_recurrent/search_buffer.pt"),
            114081,
        ),
    }

    out: dict[str, dict] = {}
    for sd in seeds:
        hist_buf_path, s2_start = cfg_map[sd]
        seed_dir = out_root / f"v8_multi_s{sd}"
        iter1_ckpt = seed_dir / "distilled.pt"
        iter1_buf_path = seed_dir / "proc_search_buffer.pt"
        out_dir = out_root / f"v8_exit2_s{sd}"
        out_dir.mkdir(parents=True, exist_ok=True)

        blob = torch.load(iter1_ckpt, map_location="cpu", weights_only=False)
        init_sha = hashlib.sha256(iter1_ckpt.read_bytes()).hexdigest()
        width = int(blob["config"]["width"])
        b_hidden = int(blob["config"].get("belief_hidden") or 64)

        # 2 new disjoint seeds per procedural training theater (16 x 2 x 2 = 64 games)
        s2_seeds = list(range(s2_start, s2_start + 2 * len(PROC_TRAIN_SITES)))
        for s in s2_seeds:
            validate_seed(s, training=True)
        assert_disjoint_panels(v8_exit2_search=s2_seeds, v8_val=val_list, locked_test=LOCKED_TEST_SEEDS)

        buf2_path = out_dir / "proc_search_iter2.pt"
        meta2_path = out_dir / "proc_search_iter2_meta.json"
        if buf2_path.exists() and meta2_path.exists():
            proc2 = torch.load(buf2_path, map_location="cpu", weights_only=False)
            meta2 = json.loads(meta2_path.read_text())
        else:
            t0 = time.monotonic()
            search_pol = GrandRecurrentPlanPolicy(width=width, belief_hidden=b_hidden).eval()
            search_pol.load_state_dict(blob["model"])
            rng = np.random.default_rng(sd * 20011 + 73)
            proc2 = []
            cum_sims = cum_sim_turns = 0
            scores: list[float] = []
            wins = draws = 0
            with ProcVecGrandEnv(n_workers) as vec:
                for rep in range(2):
                    for idx_t, site in enumerate(PROC_TRAIN_SITES):
                        gsd = s2_start + rep * len(PROC_TRAIN_SITES) + idx_t
                        for side in (0, 1):
                            ex, st, fb = search_episode_v5(
                                vec,
                                site,
                                gsd,
                                side,
                                policy=search_pol,
                                rng=rng,
                                pop_size=pop_size,
                                quiet_stop_stride=4,
                                policy_seed=sd * 53 + rep * 17 + idx_t,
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
                                    row["iter"] = 2
                                proc2.extend(ex)
            meta2 = {
                "is_imitation_control": False,
                "init_ckpt": str(iter1_ckpt),
                "init_weights_sha256": init_sha,
                "search_seeds": [s2_seeds[0], s2_seeds[-1]],
                "cum_searched_games": len(scores),
                "wins": wins,
                "draws": draws,
                "search_score": round(float(np.mean(scores)), 4),
                "cum_sims": cum_sims,
                "cum_sim_turns": cum_sim_turns,
                "buffer_size": len(proc2),
                "search_seconds": round(time.monotonic() - t0, 2),
            }
            torch.save(proc2, buf2_path)
            meta2_path.write_text(json.dumps(meta2, indent=2, allow_nan=False) + "\n")
            print(
                f"[v8_exit2_s{sd}] ITER2 PROC SEARCH DONE in {meta2['search_seconds']/60:.1f}m | "
                f"score={meta2['search_score']:.4f} ({wins}W/{draws}D/{len(scores)}g) | buf2={len(proc2)} sims={cum_sims:,}",
                flush=True,
            )

        hist_examples = torch.load(hist_buf_path, map_location="cpu", weights_only=False)
        proc1 = torch.load(iter1_buf_path, map_location="cpu", weights_only=False)
        proc_all = list(proc1) + list(proc2)
        # Rebalance procedural vs historical effective sample weight to ~50/50
        w_hist = sum(float(r.get("weight", 1.0)) for r in hist_examples)
        w_proc = sum(float(r.get("weight", 1.0)) for r in proc_all)
        scale_p = float(np.clip(w_hist / max(w_proc, 1.0), 1.0, 4.0))
        proc_scaled = [{**r, "weight": float(r.get("weight", 1.0)) * scale_p, "kl_mask": 0.0} for r in proc_all]

        torch.manual_seed(sd + 7)
        model = GrandRecurrentPlanPolicy(width=width, belief_hidden=b_hidden).to(dev)
        model.load_state_dict(blob["model"])
        ref = copy.deepcopy(model).to(dev).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        d_hist = distill_exit_v5(
            model,
            list(hist_examples) + proc_scaled,
            current_iter=2,
            recency_decay=1.0,
            stop_weight_cap=1.35,
            iter_ref_model=ref,
            iter_kl_coef=0.08,
            epochs=14,
            min_opt_steps=280,
            lr=2.0e-4,
            weight_decay=1e-3,
            seed=sd + 89,
        )
        with ProcVecGrandEnv(n_workers) as vec:
            ev_s = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False, belief_mode="intact")
            ev_d = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode="intact")
            ev_ps = evaluate_vs_staff_sites(model, "waypoint-turn", PROC_VAL_SITES, [82001, 82002], deterministic=False, belief_mode="intact", vec=vec)
            ev_pd = evaluate_vs_staff_sites(model, "waypoint-turn", PROC_VAL_SITES, [82001, 82002], deterministic=True, belief_mode="intact", vec=vec)
        cfg = {
            "tag": f"v8_exit2_s{sd}",
            "arm": "waypoint-turn",
            "width": width,
            "recurrent": True,
            "belief_hidden": b_hidden,
            "belief_mode": "intact",
            "is_imitation_control": False,
            "init_ckpt": str(iter1_ckpt),
            "init_weights_sha256": init_sha,
        }
        torch.save({"config": cfg, "model": model.state_dict()}, out_dir / "distilled_iter2.pt")
        summary = {
            "config": cfg,
            "search_meta_iter2": meta2,
            "hist_examples": len(hist_examples),
            "proc_examples_total": len(proc_all),
            "proc_weight_scale": round(scale_p, 3),
            "distill_history": d_hist,
            "val_stoch": ev_s,
            "val_det": ev_d,
            "proc_val_stoch": {k: v for k, v in ev_ps.items() if k != "per_game"},
            "proc_val_det": {k: v for k, v in ev_pd.items() if k != "per_game"},
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(
            f"[v8_exit2_s{sd}] ITER2 DISTILL scale={scale_p:.2f} | "
            f"hist st={ev_s['score']:.4f} dt={ev_d['score']:.4f} | "
            f"proc_val st={ev_ps['score']:.4f} dt={ev_pd['score']:.4f}",
            flush=True,
        )
        out[f"v8_exit2_s{sd}"] = summary
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("multitheater", "wf", "wf_dagger", "exit2", "all"), default="all")
    p.add_argument("--out", type=Path, default=Path("results/grand_ppo_v8"))
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--wf-updates", type=int, default=35)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    args = p.parse_args()
    if args.mode in ("wf", "all"):
        run_v8_wf_discovery(
            args.out,
            ppo_updates=args.wf_updates,
            eval_every=args.eval_every,
            device=args.device,
        )
    if args.mode == "wf_dagger":
        run_v8_wf_dagger(args.out, device=args.device)
    if args.mode in ("multitheater", "all"):
        run_v8_multitheater(
            args.out,
            ppo_updates=args.updates,
            eval_every=args.eval_every,
            device=args.device,
        )
    if args.mode == "exit2":
        run_v8_multitheater_exit_iter2(args.out, device=args.device)
