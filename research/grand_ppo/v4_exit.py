"""Grand ExIt (v4): Search-Guided Plan Discovery & Neural Distillation (Expert Iteration).

Supports two strictly separated modes on the exact same 435k-parameter GrandPlanPolicy(width=32):
  - Track A (is_imitation_control=False): 100% demonstration-free Expert Iteration from random weights.
    Uses evolutionary public-waypoint plan search + neural-policy rollout continuations strictly on
    training seeds (108001+), distilling winning/improving trajectories into GrandPlanPolicy.
  - Track B (is_imitation_control=True): Warm-started from BC (bc.pt) with search-guided ExIt
    targeting unsolved seats (Waterloo France side_0) and super-staff (>50%) play with KL retention.

At evaluation / deployment time, the trained neural policy runs single-forward-pass inference from
strictly public observations with ZERO simulator calls, ZERO save/restore, and ZERO search.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from research.independent.orders import UNTARGETED
from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .obs import SITES, active_corps_info, build_orders_multi, encode_observation
from .plans import (
    MAX_ORDERS,
    GrandPlanPolicy,
    GrandRecurrentPlanPolicy,
    PlanMemory,
    batch_states,
    decision_state,
    destination_mask,
)
from .train import _sample_isolated
from .v3 import JOBS, validate_seed
from .v3_bc import _pack_state, _unpack_state, encode_staff_action
from .v3_train import _fmt_sites, evaluate_vs_staff
from .vec_env import VecGrandEnv

DEFAULT_REVIEW_TURNS = (1, 2, 16, 32, 48, 64, 80)
PACED_REVIEW_TURNS = (1, 2, 10, 16, 22, 28, 34, 40, 46, 52, 58, 64, 70, 76, 82, 88, 94)


def _public_step_metrics(obs: dict, side: int) -> tuple[float, float, float]:
    """Return strictly public (goal_balance, corps_proximity_to_unowned_goals, own_cohesion)."""
    own_val = opp_val = tot_val = 0.0
    unowned: list[tuple[int, int]] = []
    w = int(obs["width"])
    for g in obs["goals"]:
        v = float(g.get("value", 1))
        tot_val += v
        owner = int(g.get("owner", -1))
        if owner == side:
            own_val += v
        else:
            if owner >= 0:
                opp_val += v
            unowned.append(divmod(int(g["i"]), w))
    goal_bal = (own_val - opp_val) / max(tot_val, 1.0)

    armies = [a for a in obs["strategy"]["armies"] if int(a.get("side", side)) == side]
    cohesion = (
        float(np.mean([float(a.get("cohesion", 0.0)) for a in armies])) / 100.0
        if armies
        else 0.0
    )

    if unowned and obs["corps"]:
        units = {u["id"]: u for u in obs["units"]}
        dists = []
        for c in obs["corps"]:
            members = [units[uid] for uid in c["ids"] if uid in units]
            if not members:
                continue
            lead = members[0]["i"]
            cy, cx = divmod(int(lead), w)
            dmin = min(abs(cy - gy) + abs(cx - gx) for gy, gx in unowned)
            dists.append(max(0.0, 1.0 - dmin / 32.0))
        prox = float(np.mean(dists)) if dists else 0.0
    else:
        prox = 1.0 if not unowned else 0.0

    return goal_bal, prox, cohesion


def _sample_random_plan(
    obs: dict,
    enc: dict,
    legal: np.ndarray,
    rng: np.random.Generator,
    *,
    min_orders: int = 1,
    max_orders: int = MAX_ORDERS,
    prefer_slots: list[int] | None = None,
) -> list[dict]:
    corps = list(enc["corps"].keys())
    if not corps:
        return []
    pool = [s for s in (prefer_slots or []) if s in enc["corps"]] or corps
    lo = min(min_orders, len(pool))
    hi = min(max_orders, len(pool))
    n = int(rng.integers(lo, hi + 1)) if hi >= lo and hi > 0 else 0
    if n == 0:
        return []
    chosen = rng.choice(pool, size=n, replace=False)
    orders = []
    for sc in chosen:
        sc_i = int(sc)
        cid = enc["corps"][sc_i]["corps_id"]
        m = obs["modes"][int(rng.integers(len(obs["modes"])))]
        o: dict = {"c": cid, "mode": m}
        if m not in UNTARGETED:
            valid_t = np.flatnonzero(legal[sc_i])
            if len(valid_t) == 0:
                continue
            o["target"] = int(rng.choice(valid_t))
        orders.append(o)
    return orders


def _mutate_plan(
    plan: list[dict],
    obs: dict,
    enc: dict,
    legal: np.ndarray,
    rng: np.random.Generator,
) -> list[dict]:
    id_to_slot = {info["corps_id"]: s for s, info in enc["corps"].items()}
    orders = [dict(o) for o in plan if int(o["c"]) in id_to_slot]
    n_mut = int(rng.integers(1, 3))
    corps = list(enc["corps"].keys())
    for _ in range(n_mut):
        op = rng.random()
        if orders and op < 0.22:
            orders.pop(int(rng.integers(len(orders))))
        elif orders and op < 0.78:
            idx = int(rng.integers(len(orders)))
            sc = id_to_slot[int(orders[idx]["c"])]
            m = obs["modes"][int(rng.integers(len(obs["modes"])))]
            o: dict = {"c": int(orders[idx]["c"]), "mode": m}
            if m not in UNTARGETED:
                valid_t = np.flatnonzero(legal[sc])
                if len(valid_t) == 0:
                    continue
                o["target"] = int(rng.choice(valid_t))
            orders[idx] = o
        elif len(orders) < min(MAX_ORDERS, len(corps)):
            used = {int(o["c"]) for o in orders}
            avail = [sc for sc in corps if enc["corps"][sc]["corps_id"] not in used]
            if avail:
                sc = int(rng.choice(avail))
                m = obs["modes"][int(rng.integers(len(obs["modes"])))]
                o = {"c": enc["corps"][sc]["corps_id"], "mode": m}
                if m not in UNTARGETED:
                    valid_t = np.flatnonzero(legal[sc])
                    if len(valid_t) == 0:
                        continue
                    o["target"] = int(rng.choice(valid_t))
                orders.append(o)
    return orders


@torch.no_grad()
def _propose_from_policy(
    policy: GrandPlanPolicy,
    obs: dict,
    enc: dict,
    state: dict,
    n_samples: int,
    rng: np.random.Generator,
    *,
    temps: tuple[float, ...] = (0.0, 0.8, 1.0, 1.3),
) -> list[list[dict]]:
    """Draw deterministic + temperature-scaled stochastic legal waypoint proposals from policy."""
    if n_samples <= 0:
        return []
    x = batch_states([state] * n_samples, torch.device("cpu"))
    t_arr = np.array([temps[i % len(temps)] for i in range(n_samples)], dtype=np.float32)
    gen = torch.Generator().manual_seed(int(rng.integers(1, 2**31 - 1)))

    def sample_fn(logits: torch.Tensor, k: int, factor: int) -> torch.Tensor:
        picks = []
        for i in range(n_samples):
            row = logits[i]
            temp = float(t_arr[i])
            if temp <= 1e-6:
                picks.append(int(row.argmax().item()))
            else:
                scaled = torch.where(row > -1e8, row / temp, row)
                probs = scaled.softmax(-1)
                picks.append(int(torch.multinomial(probs, 1, generator=gen).item()))
        return torch.tensor(picks, dtype=torch.long)

    out = policy(x, False, sample=sample_fn)
    acts = out["actions"].numpy()
    proposals = []
    for i in range(n_samples):
        actors, modes, targets = acts[i, :-1].reshape(MAX_ORDERS, 3).T
        proposals.append(build_orders_multi(obs, enc["corps"], actors, modes, targets))
    return proposals


def _plan_key(orders: list[dict]) -> tuple:
    return tuple(sorted((int(o["c"]), str(o["mode"]), int(o.get("target", -1))) for o in orders))


def _eval_candidate_plans(
    vec: VecGrandEnv,
    snap: dict,
    site: str,
    seed: int,
    side: int,
    plans: list[list[dict]],
    *,
    rollout_policy: GrandPlanPolicy | None,
    future_review_turns: set[int],
    policy_seed: int,
    init_mem: PlanMemory | None = None,
) -> tuple[list[dict], int]:
    """Roll out candidate plans in parallel across VecGrandEnv workers, returning fitness & sim turns."""
    results: list[dict] = []
    total_sim_turns = 0

    for start in range(0, len(plans), vec.n_envs):
        chunk = plans[start : start + vec.n_envs]
        n_c = len(chunk)

        if rollout_policy is None or not future_review_turns:
            # Fast pure-Node parallel rollout (standing orders after candidate plan)
            def _run_stop(slot_i: int, orders: list[dict]) -> dict:
                slot = vec.slots[slot_i]
                slot.env.restore(snap, side=side)
                obs, rew, done = slot.env.step(orders, opponent="staff")
                gb_s = pr_s = ch_s = 0.0
                n_t = 1
                while not done:
                    gb, pr, ch = _public_step_metrics(obs, side)
                    gb_s += gb
                    pr_s += pr
                    ch_s += ch
                    obs, rew, done = slot.env.step([], opponent="staff")
                    n_t += 1
                res = obs["strategy"]["result"]["sides"]
                margin = float(res[side]["score"] - res[1 - side]["score"])
                win = 0.5 * (float(rew) + 1.0)
                coll = bool(not res[side]["standing"])
                denom = max(n_t - 1, 1)
                eff_margin = -12.0 if coll else margin
                fit = (
                    200.0 * win
                    - (80.0 if coll else 0.0)
                    + 3.0 * eff_margin
                    + 4.0 * (gb_s / denom)
                    + 3.0 * (pr_s / denom)
                    + 1.0 * (ch_s / denom)
                )
                return {
                    "fit": float(fit),
                    "reward": float(rew),
                    "margin": margin,
                    "collapsed": coll,
                    "sim_turns": n_t,
                }

            futs = [vec._pool.submit(_run_stop, i, p) for i, p in enumerate(chunk)]
            for fut in futs:
                r = fut.result()
                total_sim_turns += r["sim_turns"]
                results.append(r)
        else:
            # Fast neural-guided rollout: advance directly inside Node workers between review turns
            # without running 64x64 encode_observation on intermediate STOP turns (~15x faster!),
            # while still updating per-slot PlanMemory on EVERY intermediate turn so history features
            # (time-in-order, 1-turn fatigue delta) match live deployment bit-for-bit.
            mems = [
                copy.deepcopy(init_mem) if init_mem is not None else PlanMemory()
                for _ in range(n_c)
            ]

            def _advance_to_review(slot_i: int, first_orders: list[dict] | None, *, do_restore: bool) -> dict:
                slot = vec.slots[slot_i]
                slot_mem = mems[slot_i]
                if do_restore:
                    slot.site, slot.side, slot.seed = site, side, seed
                    slot.env.restore(snap, side=side)
                gb_s = pr_s = ch_s = 0.0
                n_t = 0
                orders = first_orders if first_orders is not None else []
                obs, rew, done = slot.env.step(orders, opponent="staff")
                slot.obs = obs
                n_t += 1
                while not done and int(obs["turn"]) not in future_review_turns:
                    gb, pr, ch = _public_step_metrics(obs, side)
                    gb_s += gb
                    pr_s += pr
                    ch_s += ch
                    slot_mem.observe(obs, {"corps": active_corps_info(obs, slot.routes)})
                    obs, rew, done = slot.env.step([], opponent="staff")
                    slot.obs = obs
                    n_t += 1
                if done:
                    res = obs["strategy"]["result"]["sides"]
                    return {
                        "done": True,
                        "reward": float(rew),
                        "margin": float(res[side]["score"] - res[1 - side]["score"]),
                        "collapsed": bool(not res[side]["standing"]),
                        "gb": gb_s,
                        "pr": pr_s,
                        "ch": ch_s,
                        "n_t": n_t,
                    }
                gb, pr, ch = _public_step_metrics(obs, side)
                enc = encode_observation(
                    obs, slot.terrain_ch, slot.limit, slot.site, slot.routes, legacy_weather=vec.legacy_weather
                )
                hist = slot_mem.observe(obs, enc)
                return {
                    "done": False,
                    "enc": enc,
                    "hist": hist,
                    "gb": gb_s + gb,
                    "pr": pr_s + pr,
                    "ch": ch_s + ch,
                    "n_t": n_t,
                }

            # Ensure terrain_ch/routes are initialized on all worker slots for this (site, seed, side)
            ref_slot = vec.slots[0]
            for i in range(n_c):
                vec.slots[i].site, vec.slots[i].side, vec.slots[i].seed = site, side, seed
                vec.slots[i].limit = ref_slot.limit
                vec.slots[i].terrain_ch = ref_slot.terrain_ch
                vec.slots[i].routes = ref_slot.routes

            init_futs = [vec._pool.submit(_advance_to_review, i, p, do_restore=True) for i, p in enumerate(chunk)]
            encs: dict[int, dict] = {}
            hists: dict[int, np.ndarray] = {}
            acc = [{"gb": 0.0, "pr": 0.0, "ch": 0.0, "n_t": 0} for _ in range(n_c)]
            done_info: dict[int, dict] = {}
            live: list[int] = []
            for i, fut in enumerate(init_futs):
                sr = fut.result()
                acc[i]["gb"] += sr["gb"]
                acc[i]["pr"] += sr["pr"]
                acc[i]["ch"] += sr["ch"]
                acc[i]["n_t"] += sr["n_t"]
                if sr["done"]:
                    done_info[i] = sr
                else:
                    encs[i] = sr["enc"]
                    hists[i] = sr["hist"]
                    live.append(i)

            while live:
                use_rec = isinstance(rollout_policy, GrandRecurrentPlanPolicy)
                states = []
                for i in live:
                    if use_rec:
                        b_seq, b_len = mems[i].belief_window(mode="intact")
                        states.append(
                            decision_state(
                                vec.slots[i].obs, encs[i], hists[i], True, belief_seq=b_seq, belief_len=b_len
                            )
                        )
                    else:
                        states.append(decision_state(vec.slots[i].obs, encs[i], hists[i], True))
                slots_ns = [
                    SimpleNamespace(
                        seed=seed * len(SITES) + (SITES.index(site) if site in SITES else 100 + (zlib.crc32(site.encode()) % 899)) + i * 97,
                        obs=vec.slots[i].obs,
                    )
                    for i in live
                ]

                def _samp(logits, k, factor, slots_ns=slots_ns):
                    return _sample_isolated(
                        logits,
                        deterministic=True,
                        policy_seed=policy_seed,
                        slots=slots_ns,
                        step_k=k,
                        factor=factor,
                    )

                with torch.no_grad():
                    out = rollout_policy(batch_states(states, torch.device("cpu")), False, sample=_samp)
                acts = out["actions"].numpy()
                orders_map: dict[int, list[dict]] = {}
                for j, i in enumerate(live):
                    actors, modes, targets = acts[j, :-1].reshape(MAX_ORDERS, 3).T
                    orders_map[i] = build_orders_multi(
                        vec.slots[i].obs, encs[i]["corps"], actors, modes, targets
                    )

                step_futs = {
                    i: vec._pool.submit(_advance_to_review, i, orders_map[i], do_restore=False)
                    for i in live
                }
                live = []
                for i, fut in step_futs.items():
                    sr = fut.result()
                    acc[i]["gb"] += sr["gb"]
                    acc[i]["pr"] += sr["pr"]
                    acc[i]["ch"] += sr["ch"]
                    acc[i]["n_t"] += sr["n_t"]
                    if sr["done"]:
                        done_info[i] = sr
                    else:
                        encs[i] = sr["enc"]
                        hists[i] = sr["hist"]
                        live.append(i)

            for i in range(n_c):
                info = done_info[i]
                denom = max(acc[i]["n_t"] - 1, 1)
                win = 0.5 * (float(info["reward"]) + 1.0)
                margin = float(info["margin"])
                coll = bool(info["collapsed"])
                eff_margin = -12.0 if coll else margin
                fit = (
                    200.0 * win
                    - (80.0 if coll else 0.0)
                    + 3.0 * eff_margin
                    + 4.0 * (acc[i]["gb"] / denom)
                    + 3.0 * (acc[i]["pr"] / denom)
                    + 1.0 * (acc[i]["ch"] / denom)
                )
                total_sim_turns += acc[i]["n_t"]
                results.append(
                    {
                        "fit": float(fit),
                        "reward": float(info["reward"]),
                        "margin": margin,
                        "collapsed": coll,
                        "sim_turns": acc[i]["n_t"],
                    }
                )

    return results, total_sim_turns


def search_episode(
    vec: VecGrandEnv,
    site: str,
    seed: int,
    side: int,
    *,
    policy: GrandPlanPolicy | None = None,
    rng: np.random.Generator,
    review_turns: tuple[int, ...] = DEFAULT_REVIEW_TURNS,
    pop_size: int = 24,
    n_gens: int = 2,
    n_elites: int = 4,
    quiet_stop_stride: int = 5,
    policy_seed: int = 101,
    search_mode: str = "evo",
) -> tuple[list[dict], dict]:
    """Run search-guided campaign discovery on ONE training (site, seed, side).

    Supports:
      - search_mode='evo': full-army evolutionary waypoint search at coarse review_turns.
      - search_mode='coord_paced': Turn 1-2 per-corps public-goal coordinate ascent followed
        by 6-turn paced legal mode/goal/rest-resume search (with policy proposals & neural
        rollout continuations on Iter >= 2).
    """
    validate_seed(seed, training=True)
    enc, _ = vec.reset_one(0, site, seed, side)
    mem = PlanMemory()
    if search_mode == "coord_paced" and review_turns == DEFAULT_REVIEW_TURNS:
        review_turns = PACED_REVIEW_TURNS
    review_set = set(review_turns)
    raw_steps: list[dict] = []
    done = False
    total_sims = 0
    total_sim_turns = 0
    ordered_on_t1: set[int] = set()
    active_reviews = 0

    while not done:
        obs = vec.slots[0].obs
        turn = int(obs["turn"])
        hist = mem.observe(obs, enc)
        state = decision_state(obs, enc, hist, True)

        if turn in review_set:
            snap = vec.slots[0].env.save()
            legal = destination_mask(obs, enc, True)
            future_revs = {t for t in review_set if t > turn}

            if search_mode == "coord_paced" and turn in (1, 2):
                # Systematic per-corps coordinate ascent over strictly public objectives + hold/rally
                goals = [int(g["i"]) for g in obs["goals"]]
                corps_keys = list(enc["corps"].keys())
                if turn == 2 and ordered_on_t1:
                    unordered = [sc for sc in corps_keys if enc["corps"][sc]["corps_id"] not in ordered_on_t1]
                    ordered = [sc for sc in corps_keys if enc["corps"][sc]["corps_id"] in ordered_on_t1]
                    corps_keys = unordered + ordered
                base_orders: list[dict] = []
                # Optionally seed coordinate ascent with policy greedy opening if it improves on STOP
                if policy is not None:
                    pol_cands = [[]] + _propose_from_policy(policy, obs, enc, state, 4, rng)
                    dedup_pol: list[list[dict]] = []
                    pk_seen: set[tuple] = set()
                    for pc in pol_cands:
                        k = _plan_key(pc)
                        if k not in pk_seen:
                            pk_seen.add(k)
                            dedup_pol.append(pc)
                    pfits, pst = _eval_candidate_plans(
                        vec, snap, site, seed, side, dedup_pol,
                        rollout_policy=policy, future_review_turns=future_revs, policy_seed=policy_seed,
                        init_mem=mem,
                    )
                    total_sims += len(dedup_pol)
                    total_sim_turns += pst
                    bi = int(np.argmax([f["fit"] for f in pfits]))
                    if pfits[bi]["reward"] > 0 and pfits[bi]["margin"] >= 4.0 and not pfits[bi]["collapsed"]:
                        base_orders = dedup_pol[bi]
                        corps_keys = []
                    elif bi > 0 and pfits[bi]["fit"] > pfits[0]["fit"] + 0.05:
                        base_orders = dedup_pol[bi]
                        used_cids = {int(o["c"]) for o in base_orders}
                        corps_keys = [sc for sc in corps_keys if enc["corps"][sc]["corps_id"] not in used_cids]
                for sc in corps_keys:
                    if len(base_orders) >= MAX_ORDERS:
                        break
                    cid = enc["corps"][sc]["corps_id"]
                    valid_goals = [g for g in goals if legal[sc, g]]
                    cands: list[list[dict]] = [[]]
                    for g in valid_goals:
                        cands.append([{"c": cid, "mode": "press", "target": g}])
                        cands.append([{"c": cid, "mode": "march", "target": g}])
                    cands.append([{"c": cid, "mode": "hold"}])
                    cands.append([{"c": cid, "mode": "rally"}])
                    plans = [base_orders + c for c in cands]
                    fits, st = _eval_candidate_plans(
                        vec, snap, site, seed, side, plans,
                        rollout_policy=policy, future_review_turns=future_revs, policy_seed=policy_seed,
                        init_mem=mem,
                    )
                    total_sims += len(plans)
                    total_sim_turns += st
                    best_i = int(np.argmax([f["fit"] for f in fits]))
                    if best_i > 0 and fits[best_i]["fit"] > fits[0]["fit"] + 0.05:
                        base_orders = plans[best_i]
                        if fits[best_i]["reward"] > 0 and fits[best_i]["margin"] >= 6.0 and not fits[best_i]["collapsed"]:
                            break
                chosen_orders = base_orders
            elif search_mode == "coord_paced":
                # Paced mid-game review: 1-2 parallel batches of legal tempo/goal/policy revisions
                goals = [int(g["i"]) for g in obs["goals"]]
                corps_keys = list(enc["corps"].keys())
                units = {u["id"]: u for u in obs["units"]}
                corps_info = []
                for sc in corps_keys:
                    c = obs["corps"][sc]
                    mems = [units[u] for u in c["ids"] if u in units]
                    fat = float(np.mean([u["fatigue"] for u in mems])) if mems else 0.0
                    cur = c["pending"] or c["order"]
                    corps_info.append((sc, c["id"], fat, cur["mode"], cur.get("target", -1)))

                pop = [[]]
                seen_keys = {_plan_key([])}

                def _add_p(p: list[dict]) -> None:
                    p = p[:MAX_ORDERS]
                    k = _plan_key(p)
                    if k not in seen_keys:
                        seen_keys.add(k)
                        pop.append(p)

                if policy is not None:
                    for p in _propose_from_policy(policy, obs, enc, state, min(6, pop_size - 1), rng):
                        _add_p(p)

                tired_press = [ci for ci in corps_info if ci[3] in ("press", "march") and ci[2] >= 20.0]
                if tired_press:
                    _add_p([{"c": ci[1], "mode": "hold"} for ci in sorted(tired_press, key=lambda x: -x[2])[:MAX_ORDERS]])
                    _add_p([{"c": ci[1], "mode": "rally"} for ci in sorted(tired_press, key=lambda x: -x[2])[:MAX_ORDERS]])
                    _add_p([{"c": ci[1], "mode": "hold"} for ci in sorted(tired_press, key=lambda x: -x[2])[:2]])
                resting = [ci for ci in corps_info if ci[3] in ("hold", "rally", "reserve")]
                if resting:
                    for m_res in ("press", "march"):
                        p_res = []
                        for sc, cid, _fat, _cm, ct in sorted(resting, key=lambda x: x[2])[:MAX_ORDERS]:
                            vg = [g for g in goals if legal[sc, g]]
                            if vg:
                                tgt = ct if (ct in vg) else int(rng.choice(vg))
                                p_res.append({"c": cid, "mode": m_res, "target": tgt})
                        if p_res:
                            _add_p(p_res)

                att = 0
                while len(pop) < pop_size and att < pop_size * 4:
                    att += 1
                    n_o = int(rng.integers(1, min(MAX_ORDERS, len(corps_keys)) + 1)) if corps_keys else 0
                    if n_o == 0:
                        break
                    chosen_sc = rng.choice(corps_keys, size=n_o, replace=False)
                    p_rnd = []
                    for sc_v in chosen_sc:
                        sc_i = int(sc_v)
                        cid = enc["corps"][sc_i]["corps_id"]
                        m_pick = str(rng.choice(["press", "march", "hold", "rally"]))
                        o_d: dict = {"c": cid, "mode": m_pick}
                        if m_pick in ("press", "march"):
                            vg = [g for g in goals if legal[sc_i, g]]
                            if not vg:
                                continue
                            o_d["target"] = int(rng.choice(vg))
                        p_rnd.append(o_d)
                    _add_p(p_rnd)

                fits, st = _eval_candidate_plans(
                    vec, snap, site, seed, side, pop,
                    rollout_policy=policy, future_review_turns=future_revs, policy_seed=policy_seed,
                    init_mem=mem,
                )
                total_sims += len(pop)
                total_sim_turns += st
                best_i = int(np.argmax([f["fit"] for f in fits]))
                chosen_orders = pop[best_i] if fits[best_i]["fit"] > fits[0]["fit"] + 0.05 else []
            else:
                # Build deduplicated initial population (always anchored by STOP = [])
                pop = [[]]
                seen_keys = {_plan_key([])}

                def _add(p: list[dict]) -> None:
                    k = _plan_key(p)
                    if k not in seen_keys:
                        seen_keys.add(k)
                        pop.append(p)

                if policy is not None:
                    n_pol = min(10, pop_size - 1)
                    for p in _propose_from_policy(policy, obs, enc, state, n_pol, rng):
                        _add(p)
                    # Also add 1-step mutations of the policy's greedy plan
                    if len(pop) > 1:
                        base_pol = pop[1]
                        for _ in range(4):
                            _add(_mutate_plan(base_pol, obs, enc, legal, rng))

                # Fill remaining population with uniform legal waypoint plans
                prefer = None
                if turn == 2 and ordered_on_t1:
                    prefer = [
                        sc for sc, info in enc["corps"].items() if info["corps_id"] not in ordered_on_t1
                    ]
                min_o = 3 if (turn == 1 and policy is None) else 1
                attempts = 0
                while len(pop) < pop_size and attempts < pop_size * 4:
                    attempts += 1
                    _add(_sample_random_plan(obs, enc, legal, rng, min_orders=min_o, max_orders=MAX_ORDERS, prefer_slots=prefer))

                fits, st = _eval_candidate_plans(
                    vec,
                    snap,
                    site,
                    seed,
                    side,
                    pop,
                    rollout_policy=policy,
                    future_review_turns=future_revs,
                    policy_seed=policy_seed,
                    init_mem=mem,
                )
                total_sims += len(pop)
                total_sim_turns += st

                gens_here = (n_gens + 1) if turn == 1 else n_gens
                for _g in range(gens_here):
                    order_idx = np.argsort([-f["fit"] for f in fits])
                    elites = [pop[i] for i in order_idx[:n_elites]]
                    el_fits = [fits[i] for i in order_idx[:n_elites]]
                    if el_fits[0]["reward"] > 0 and el_fits[0]["margin"] >= 4.0 and not el_fits[0]["collapsed"]:
                        break
                    n_children = min(12, max(2, pop_size // 2))
                    children: list[list[dict]] = []
                    ch_keys = set(seen_keys)
                    c_att = 0
                    while len(children) < n_children and c_att < n_children * 4:
                        c_att += 1
                        parent = elites[len(children) % len(elites)]
                        cand = _mutate_plan(parent, obs, enc, legal, rng)
                        ck = _plan_key(cand)
                        if ck not in ch_keys:
                            ch_keys.add(ck)
                            seen_keys.add(ck)
                            children.append(cand)
                    if not children:
                        break
                    ch_fits, ch_st = _eval_candidate_plans(
                        vec,
                        snap,
                        site,
                        seed,
                        side,
                        children,
                        rollout_policy=policy,
                        future_review_turns=future_revs,
                        policy_seed=policy_seed,
                        init_mem=mem,
                    )
                    total_sims += len(children)
                    total_sim_turns += ch_st
                    pop = elites + children
                    fits = el_fits + ch_fits

                best_i = int(np.argmax([f["fit"] for f in fits]))
                chosen_orders = pop[best_i]

            if turn == 1:
                ordered_on_t1 = {int(o["c"]) for o in chosen_orders}
            if chosen_orders:
                active_reviews += 1

            # Restore primary slot 0 and execute chosen plan
            vec.slots[0].site, vec.slots[0].side, vec.slots[0].seed = site, side, seed
            vec.slots[0].env.restore(snap, side=side)
            act = encode_staff_action(obs, enc, chosen_orders, state, dur_idx=0)
            raw_steps.append({"turn": turn, "state": state, "actions": act, "is_review": True, "has_orders": bool(chosen_orders)})
            sr = vec._step_one(0, chosen_orders, "staff")
        else:
            if turn % quiet_stop_stride == 0:
                act = np.zeros(3 * MAX_ORDERS + 1, dtype=np.int64)
                raw_steps.append({"turn": turn, "state": state, "actions": act, "is_review": False, "has_orders": False})
            sr = vec._step_one(0, [], "staff")

        total_sim_turns += 1
        done = sr["done"]
        if not done:
            enc = sr["enc"]
        else:
            info = sr["info"]

    rew = float(info["reward"])
    margin = float(info["margin"])
    coll = bool(info["collapsed"])

    # Assign episode quality weight for ExIt distillation (never distill catastrophic collapses)
    if rew > 0 and not coll:
        ep_weight = 3.0 if (site == "waterloo" and side == 0) or site == "austerlitz" else 2.0
    elif rew == 0 and not coll:
        ep_weight = 1.5
    elif not coll and margin >= -4.0:
        ep_weight = 0.75
    else:
        ep_weight = 0.0

    examples: list[dict] = []
    if ep_weight > 0.0:
        for st in raw_steps:
            # Upweight active multi-order turns slightly so STOP turns don't drown out coordination
            step_w = ep_weight * (2.0 if st["has_orders"] else 1.0)
            examples.append(
                {
                    "state": _pack_state(st["state"]),
                    "actions": st["actions"],
                    "ret": rew,
                    "margin": margin / 8.0,
                    "collapse": float(coll),
                    "weight": float(step_w),
                    "site": site,
                    "side": side,
                }
            )

    ep_stat = {
        "site": site,
        "side": side,
        "seed": seed,
        "reward": rew,
        "margin": margin,
        "collapsed": coll,
        "turns": int(info["turns"]),
        "active_reviews": active_reviews,
        "ep_weight": ep_weight,
        "kept_examples": len(examples),
        "sims": total_sims,
        "sim_turns": total_sim_turns,
    }
    return examples, ep_stat


def distill_exit(
    model: GrandPlanPolicy,
    examples: list[dict],
    *,
    ref_model: GrandPlanPolicy | None = None,
    kl_coef: float = 0.0,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 8e-4,
    seed: int = 42,
) -> list[dict]:
    """Distill search-discovered public trajectories into GrandPlanPolicy with optional forward KL."""
    if not examples:
        return []
    dev = next(model.parameters()).device
    use_kl = ref_model is not None and kl_coef > 0.0
    if ref_model is not None:
        ref_model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed * 997 + 31)
    n = len(examples)
    n_chunks = max(1, math.ceil(n / batch_size))
    hist = []

    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        frac = (ep - 1) / max(epochs - 1, 1)
        lr_now = (0.1 * lr) + 0.5 * (0.9 * lr) * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        model.train()
        nlls, vfs, auxs, kls = [], [], [], []
        perm = torch.randperm(n, generator=gen)
        for idxs in perm.tensor_split(n_chunks):
            batch = [examples[j] for j in idxs.tolist()]
            x = batch_states([_unpack_state(row["state"]) for row in batch], dev)
            actions = torch.from_numpy(np.stack([row["actions"] for row in batch])).to(dev)
            ret = torch.tensor([row["ret"] for row in batch], device=dev, dtype=torch.float32)
            margin = torch.tensor([row["margin"] for row in batch], device=dev, dtype=torch.float32)
            collapse = torch.tensor([row["collapse"] for row in batch], device=dev, dtype=torch.float32)
            # Mild label smoothing keeps collapse logits bounded when filtered ExIt buffers have 0 collapses
            collapse_smooth = collapse * 0.96 + 0.02
            weights = torch.tensor([row["weight"] for row in batch], device=dev, dtype=torch.float32)
            kl_mask = torch.tensor([row.get("kl_mask", 1.0) for row in batch], device=dev, dtype=torch.float32)
            w_norm = weights / weights.mean().clamp_min(1e-6)

            out = model(x, False, actions=actions, return_dists=use_kl)
            valid = out["factor_valid"]
            denom = valid.sum(dim=1).clamp_min(1.0)
            per_ex_nll = -(out["factor_logp"] * valid).sum(dim=1) / denom
            nll = (per_ex_nll * w_norm).mean()
            vf = F.mse_loss(out["value"], ret)
            aux = F.smooth_l1_loss(out["margin"], margin) + F.binary_cross_entropy_with_logits(
                out["collapse"], collapse_smooth
            )

            kl_loss = torch.zeros((), device=dev)
            if use_kl:
                with torch.no_grad():
                    ref_out = ref_model(x, False, actions=actions, return_dists=True)
                kl_factors = []
                for f_idx, (lp_r, lp_n) in enumerate(zip(ref_out["dists"], out["dists"], strict=True)):
                    if lp_r is None:
                        continue
                    p_r = lp_r.exp()
                    kl_f = (p_r * (lp_r.clamp_min(-100.0) - lp_n.clamp_min(-100.0))).sum(dim=-1)
                    kl_factors.append(kl_f * valid[:, f_idx])
                per_ex_kl = torch.stack(kl_factors, dim=1).sum(dim=1) / denom
                if float(kl_mask.sum().item()) > 0.0:
                    kl_loss = (per_ex_kl * kl_mask).sum() / kl_mask.sum().clamp_min(1.0)

            loss = nll + 0.5 * vf + 0.25 * aux + kl_coef * kl_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            nlls.append(float(nll.item()))
            vfs.append(float(vf.item()))
            auxs.append(float(aux.item()))
            kls.append(float(kl_loss.item()))

        hist.append(
            {
                "epoch": ep,
                "lr": round(lr_now, 6),
                "nll": round(float(np.mean(nlls)), 4),
                "vf_loss": round(float(np.mean(vfs)), 4),
                "aux_loss": round(float(np.mean(auxs)), 4),
                "kl_loss": round(float(np.mean(kls)), 4),
                "sec": round(time.monotonic() - t0, 2),
            }
        )
    return hist


def run_exit(
    out_dir: Path,
    *,
    n_iters: int = 3,
    seeds_per_iter: int = 10,
    train_start: int = 108001,
    width: int = 32,
    pop_size: int = 24,
    n_gens: int = 2,
    distill_epochs: int = 10,
    lr: float = 6e-4,
    seed: int = 42,
    val_seeds: list[int] | None = None,
    device: str = "mps",
    init_ckpt: Path | None = None,
    kl_coef: float = 0.0,
    kl_exclude_seats: tuple[tuple[str, int], ...] = (),
    bc_replay_examples: list[dict] | None = None,
    extra_waterloo_france_seeds: int = 0,
    n_workers: int = 12,
    search_mode: str = "evo",
    quiet_stop_stride: int = 5,
    select_metric: str = "stoch",
    tag: str = "v4_exit_pure",
) -> dict:
    """Run multi-iteration Expert Iteration (search -> distill -> neural-eval) with full cost accounting."""
    if n_workers < len(JOBS):
        raise ValueError(f"n_workers ({n_workers}) must be >= len(JOBS) ({len(JOBS)})")
    if select_metric not in ("stoch", "det"):
        raise ValueError("select_metric must be 'stoch' or 'det'")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "final.pt").exists() or (out_dir / "summary.json").exists():
        raise FileExistsError(f"Choose a fresh output directory for {out_dir}")

    val_list = list(val_seeds) if val_seeds is not None else list(DEV_EVAL_SEEDS[:8])
    total_train_seeds = n_iters * (seeds_per_iter + extra_waterloo_france_seeds)
    train_seed_list = list(range(train_start, train_start + total_train_seeds))
    for sd in train_seed_list:
        validate_seed(sd, training=True)
    assert_disjoint_panels(
        exit_train=train_seed_list,
        exit_val=val_list,
        exit_locked_test=LOCKED_TEST_SEEDS,
    )

    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")
    torch.manual_seed(seed)
    model = GrandPlanPolicy(width=width).to(dev)
    ref_model: GrandPlanPolicy | None = None
    init_sha: str | None = None
    is_imitation = (init_ckpt is not None) or bool(bc_replay_examples)
    if init_ckpt is not None:
        blob = torch.load(init_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(blob["model"])
        init_sha = hashlib.sha256(Path(init_ckpt).read_bytes()).hexdigest()
        if kl_coef > 0.0:
            ref_model = copy.deepcopy(model).to(dev).eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

    config = {
        "tag": tag,
        "arm": "waypoint-turn",
        "is_imitation_control": is_imitation,
        "n_iters": n_iters,
        "seeds_per_iter": seeds_per_iter,
        "extra_waterloo_france_seeds": extra_waterloo_france_seeds,
        "train_start": train_start,
        "train_seed_range": [train_seed_list[0], train_seed_list[-1]],
        "dev_seeds": val_list,
        "width": width,
        "pop_size": pop_size,
        "n_gens": n_gens,
        "distill_epochs": distill_epochs,
        "lr": lr,
        "seed": seed,
        "device": str(dev),
        "init_ckpt": str(init_ckpt) if init_ckpt else None,
        "init_weights_sha256": init_sha,
        "kl_coef": kl_coef,
        "kl_exclude_seats": [list(s) for s in kl_exclude_seats],
        "select_metric": select_metric,
        "search_mode": search_mode,
        "quiet_stop_stride": quiet_stop_stride,
        "review_turns": list(PACED_REVIEW_TURNS if search_mode == "coord_paced" else DEFAULT_REVIEW_TURNS),
    }

    t0 = time.monotonic()
    rng = np.random.default_rng(seed * 6151 + 19)
    replay_buffer: list[dict] = list(bc_replay_examples) if bc_replay_examples else []
    exclude_set = {(str(s), int(p)) for s, p in kl_exclude_seats}
    history: list[dict] = []
    cum_sims = 0
    cum_sim_turns = 0
    cum_searched_games = 0
    best_val_stoch = -1.0
    best_val_det = -1.0
    best_val_score = -1.0
    best_val_iter = 0
    seed_cursor = 0

    with VecGrandEnv(n_workers) as vec:
        init_stoch = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False)
        init_det = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False)
        best_val_stoch = init_stoch["score"]
        best_val_det = init_det["score"]
        best_val_score = init_stoch["score"] if select_metric == "stoch" else init_det["score"]
        for fname in ("best_val.pt", "best_val_stoch.pt", "best_val_det.pt"):
            torch.save(
                {"config": {**config, "selected_iter": 0}, "model": model.state_dict()},
                out_dir / fname,
            )
        print(
            f"[{tag}] init val stoch={init_stoch['score']:.4f} ({_fmt_sites(init_stoch)}) | "
            f"det={init_det['score']:.4f} ({_fmt_sites(init_det)})",
            flush=True,
        )

        for it in range(1, n_iters + 1):
            t_it = time.monotonic()
            # On Iter 1 without init_ckpt, search starts 100% demonstration-free from scratch (policy=None).
            # On Iter >= 2 (or when init_ckpt is given), current neural policy guides proposals & rollouts!
            search_pol = None if (it == 1 and init_ckpt is None) else copy.deepcopy(model).to("cpu").eval()

            it_seeds = train_seed_list[seed_cursor : seed_cursor + seeds_per_iter]
            seed_cursor += seeds_per_iter
            jobs = [(site, sd, side) for sd in it_seeds for site, side in JOBS]
            if extra_waterloo_france_seeds > 0:
                wf_seeds = train_seed_list[seed_cursor : seed_cursor + extra_waterloo_france_seeds]
                seed_cursor += extra_waterloo_france_seeds
                jobs.extend([("waterloo", sd, 0) for sd in wf_seeds])

            it_stats = []
            new_examples = 0
            for site, sd, side in jobs:
                ex, st = search_episode(
                    vec,
                    site,
                    sd,
                    side,
                    policy=search_pol,
                    rng=rng,
                    pop_size=pop_size,
                    n_gens=n_gens,
                    quiet_stop_stride=quiet_stop_stride,
                    policy_seed=seed * 31 + it,
                    search_mode=search_mode,
                )
                if exclude_set and (site, side) in exclude_set:
                    for row in ex:
                        row["kl_mask"] = 0.0
                replay_buffer.extend(ex)
                new_examples += len(ex)
                cum_sims += st["sims"]
                cum_sim_turns += st["sim_turns"]
                cum_searched_games += 1
                it_stats.append(st)

            t_search = time.monotonic() - t_it
            search_win = float(np.mean([(s["reward"] + 1.0) / 2.0 for s in it_stats]))
            search_margin = float(np.mean([s["margin"] for s in it_stats]))
            wf_stats = [s for s in it_stats if s["site"] == "waterloo" and s["side"] == 0]
            wf_score = float(np.mean([(s["reward"] + 1.0) / 2.0 for s in wf_stats])) if wf_stats else 0.0
            wf_margin = float(np.mean([s["margin"] for s in wf_stats])) if wf_stats else 0.0
            kept_eps = sum(1 for s in it_stats if s["ep_weight"] > 0)

            print(
                f"[{tag}] iter={it}/{n_iters} SEARCH {len(it_stats)}g in {t_search/60:.1f}m | "
                f"search_score={search_win:.3f} margin={search_margin:+.2f} "
                f"W_s0={wf_score:.3f}({wf_margin:+.2f}) kept={kept_eps}/{len(it_stats)} "
                f"new_ex={new_examples} buf={len(replay_buffer)} cum_sims={cum_sims}",
                flush=True,
            )

            # Distill cumulative buffer into neural policy (pure single-pass at test time!)
            t_d = time.monotonic()
            d_hist = distill_exit(
                model,
                replay_buffer,
                ref_model=ref_model,
                kl_coef=kl_coef,
                epochs=distill_epochs,
                lr=lr * (0.75 ** (it - 1)),
                seed=seed + it * 17,
            )
            t_dist = time.monotonic() - t_d

            ev_stoch = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False)
            ev_det = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False)
            if ev_stoch["score"] >= best_val_stoch:
                best_val_stoch = ev_stoch["score"]
                torch.save(
                    {"config": {**config, "selected_iter": it}, "model": model.state_dict()},
                    out_dir / "best_val_stoch.pt",
                )
            if ev_det["score"] >= best_val_det:
                best_val_det = ev_det["score"]
                torch.save(
                    {"config": {**config, "selected_iter": it}, "model": model.state_dict()},
                    out_dir / "best_val_det.pt",
                )
            sel_score = ev_stoch["score"] if select_metric == "stoch" else ev_det["score"]
            if sel_score >= best_val_score:
                best_val_score = sel_score
                best_val_iter = it
                torch.save(
                    {"config": {**config, "selected_iter": it}, "model": model.state_dict()},
                    out_dir / "best_val.pt",
                )

            torch.save(
                {"config": {**config, "iter": it}, "model": model.state_dict()},
                out_dir / f"iter_{it}.pt",
            )

            row = {
                "iter": it,
                "searched_games": len(it_stats),
                "cum_searched_games": cum_searched_games,
                "cum_sims": cum_sims,
                "cum_sim_turns": cum_sim_turns,
                "search_score": round(search_win, 4),
                "search_margin": round(search_margin, 3),
                "search_waterloo_s0_score": round(wf_score, 4),
                "search_waterloo_s0_margin": round(wf_margin, 3),
                "kept_episodes": kept_eps,
                "buffer_size": len(replay_buffer),
                "search_sec": round(t_search, 2),
                "distill_sec": round(t_dist, 2),
                "distill_final_nll": d_hist[-1]["nll"] if d_hist else None,
                "val_stoch": ev_stoch,
                "val_det": ev_det,
            }
            history.append(row)
            print(
                f"[{tag}] iter={it}/{n_iters} NEURAL VAL (0 search!) | "
                f"stoch={ev_stoch['score']:.4f} ({_fmt_sites(ev_stoch, per_side=True)}) org={ev_stoch['lost_org_rate']:.3f} | "
                f"det={ev_det['score']:.4f} ({_fmt_sites(ev_det, per_side=True)}) org={ev_det['lost_org_rate']:.3f} | "
                f"distill={t_dist:.1f}s nll={row['distill_final_nll']}",
                flush=True,
            )

    final_path = out_dir / "final.pt"
    torch.save({"config": config, "model": model.state_dict()}, final_path)
    best_path = out_dir / "best_val.pt"
    summary = {
        "config": config,
        "params": sum(p.numel() for p in model.parameters()),
        "engine_sha256": engine_sha256(),
        "weights_sha256": hashlib.sha256(final_path.read_bytes()).hexdigest(),
        "best_val_weights_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
        "best_val_iter": best_val_iter,
        "best_val_score": best_val_score,
        "cum_searched_games": cum_searched_games,
        "cum_sims": cum_sims,
        "cum_sim_turns": cum_sim_turns,
        "init_val_stoch": init_stoch,
        "init_val_det": init_det,
        "history": history,
        "seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        f"[{tag}] DONE in {summary['seconds']/60:.1f}m | best_val={best_val_score:.4f} @ iter {best_val_iter} | "
        f"cum_sims={cum_sims:,} cum_sim_turns={cum_sim_turns:,}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--seeds-per-iter", type=int, default=10)
    p.add_argument("--extra-wf-seeds", type=int, default=0)
    p.add_argument("--train-start", type=int, default=108001)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--pop-size", type=int, default=24)
    p.add_argument("--gens", type=int, default=2)
    p.add_argument("--distill-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--search-mode", choices=("evo", "coord_paced"), default="evo")
    p.add_argument("--quiet-stride", type=int, default=5)
    p.add_argument("--tag", type=str, default="v4_exit_pure")
    args = p.parse_args()
    run_exit(
        args.out,
        n_iters=args.iters,
        seeds_per_iter=args.seeds_per_iter,
        extra_waterloo_france_seeds=args.extra_wf_seeds,
        train_start=args.train_start,
        width=args.width,
        pop_size=args.pop_size,
        n_gens=args.gens,
        distill_epochs=args.distill_epochs,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        init_ckpt=args.init_ckpt,
        kl_coef=args.kl_coef,
        search_mode=args.search_mode,
        quiet_stop_stride=args.quiet_stride,
        tag=args.tag,
    )
