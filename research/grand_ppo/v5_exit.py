"""Grand ExIt v5: Mode-Consistent DAgger-ExIt + Demo-Free On-Policy KL-PPO Refinement.

Addresses the 68% -> 21% search-to-policy distillation gap diagnosed in Grand ExIt v4 on the
exact same 435,728-parameter GrandPlanPolicy(width=32) architecture (100% demonstration-free,
strictly public observations, zero search at evaluation/deployment time):

  1. Full-army Turn 1-2 coordinate ascent (deploying all reachable corps across Turns 1-2)
     + policy-prior-anchored early-accept (if the current policy already wins cleanly, keep
     its mode with zero extra search -> 2-3x faster & eliminates cross-seed mode-averaging).
  2. On-policy DAgger primary rollouts on Iter >= 2 (the current neural policy plays every
     turn between search waves, visiting the exact deployment state distribution while
     search repairs mistakes/collapses at review waves and reactive status-change triggers).
  3. Strict quality filtering (wins + non-collapsing draws only, with per-seat survival
     fallback) + active/STOP gradient balancing (eliminating v4's 95-98% STOP zombie drift)
     + recency weighting + iter-to-iter forward KL regularization (eliminating NLL overfitting).
  4. Optional Stage A2 demo-free On-Policy KL-PPO refinement (v3_train.train_v31 with fixed
     H1 collapse penalty, gamma=1.0, lam=0.995) anchored to the ExIt checkpoint.

LOCKED_TEST_SEEDS [92001-92016] are strictly enforced disjoint and never consulted.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .obs import SITES, build_orders_multi
from .plans import (
    MAX_ORDERS,
    GrandPlanPolicy,
    GrandRecurrentPlanPolicy,
    PlanMemory,
    batch_states,
    decision_state,
    destination_mask,
)
from .v3 import JOBS, validate_seed
from .v3_bc import _pack_state, _unpack_state, encode_staff_action
from .v3_train import _fmt_sites, evaluate_vs_staff, train_v31
from .v4_exit import (
    _eval_candidate_plans,
    _mutate_plan,
    _plan_key,
    _propose_from_policy,
)
from .vec_env import VecGrandEnv

V5_REVIEW_TURNS = (1, 2, 8, 16, 24, 34, 46, 60, 76, 92)
ROLLOUT_FUTURE_TURNS = (2, 16, 34, 60)


@torch.no_grad()
def _greedy_policy_orders(
    policy: GrandPlanPolicy,
    obs: dict,
    enc: dict,
    state: dict,
) -> list[dict]:
    """Single deterministic forward pass on CPU -> legal waypoint orders."""
    x = batch_states([state], torch.device("cpu"))
    out = policy(x, False, sample=lambda logits, k, f: logits.argmax(-1))
    act = out["actions"][0].numpy()
    actors, modes, targets = act[:-1].reshape(MAX_ORDERS, 3).T
    return build_orders_multi(obs, enc["corps"], actors, modes, targets)


def _is_clean_win(fit_row: dict, min_margin: float = 2.0) -> bool:
    return (
        float(fit_row["reward"]) > 0.0
        and not bool(fit_row["collapsed"])
        and float(fit_row["margin"]) >= min_margin
    )


def search_episode_v5(
    vec: VecGrandEnv,
    site: str,
    seed: int,
    side: int,
    *,
    policy: GrandPlanPolicy | None = None,
    rng: np.random.Generator,
    review_turns: tuple[int, ...] | None = None,
    pop_size: int = 24,
    quiet_stop_stride: int = 4,
    policy_seed: int = 101,
    min_interrupt_gap: int = 12,
    include_belief: bool = False,
) -> tuple[list[dict], dict, list[dict]]:
    """Run one mode-consistent DAgger-ExIt campaign on a single training (site, seed, side).

    On Iter 1 (policy=None): discovers full-army openings (Turns 1-2) and fatigue-aware
    mid-game revisions purely from public observations.
    On Iter >= 2 (policy!=None): plays the current policy on-policy between review waves,
    accepts policy decisions immediately when they already win cleanly (preventing cross-seed
    mode-averaging), and focuses parallel search on turning losing/collapsing positions into
    wins.
    """
    validate_seed(seed, training=True)
    enc, _ = vec.reset_one(0, site, seed, side)
    mem = PlanMemory()
    rev_turns = V5_REVIEW_TURNS if review_turns is None else review_turns
    review_set = set(rev_turns)
    raw_steps: list[dict] = []
    done = False
    total_sims = 0
    total_sim_turns = 0
    ordered_on_t1: set[int] = set()
    active_reviews = 0
    early_accepts = 0
    last_review_turn = -99

    while not done:
        obs = vec.slots[0].obs
        turn = int(obs["turn"])
        prev_status = mem.previous_status
        hist = mem.observe(obs, enc)
        status_changed = prev_status is not None and mem.previous_status != prev_status
        if include_belief or isinstance(policy, GrandRecurrentPlanPolicy):
            b_seq, b_len = mem.belief_window(mode="intact")
            state = decision_state(obs, enc, hist, True, belief_seq=b_seq, belief_len=b_len)
        else:
            state = decision_state(obs, enc, hist, True)

        # Trigger review on scheduled waves OR on a public event interrupt (after cooldown)
        do_review = (turn in review_set) or (
            min_interrupt_gap > 0
            and status_changed
            and turn >= 12
            and (turn - last_review_turn) >= min_interrupt_gap
        )

        if do_review:
            last_review_turn = turn
            snap = vec.slots[0].env.save()
            legal = destination_mask(obs, enc, True)
            future_revs = {t for t in ROLLOUT_FUTURE_TURNS if t > turn and t in review_set} or {
                t for t in review_set if t > turn
            }

            if turn in (1, 2):
                goals = [int(g["i"]) for g in obs["goals"]]
                corps_keys = list(enc["corps"].keys())
                if turn == 2 and ordered_on_t1:
                    unordered = [sc for sc in corps_keys if enc["corps"][sc]["corps_id"] not in ordered_on_t1]
                    if unordered:
                        corps_keys = unordered

                pol_best_orders: list[dict] | None = None
                pol_best_fit: dict | None = None
                skip_coord = False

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
                        vec,
                        snap,
                        site,
                        seed,
                        side,
                        dedup_pol,
                        rollout_policy=policy,
                        future_review_turns=future_revs,
                        policy_seed=policy_seed,
                        init_mem=mem,
                    )
                    total_sims += len(dedup_pol)
                    total_sim_turns += pst
                    bi = int(np.argmax([f["fit"] for f in pfits]))
                    pol_best_orders = dedup_pol[bi]
                    pol_best_fit = pfits[bi]
                    if _is_clean_win(pol_best_fit, min_margin=2.0):
                        skip_coord = True
                        early_accepts += 1

                if skip_coord and pol_best_orders is not None:
                    chosen_orders = pol_best_orders
                else:
                    # Full-army coordinate ascent over public goals (press/march/screen) + hold/rally
                    base_orders: list[dict] = []
                    base_fit: dict | None = None
                    w = int(obs["width"])
                    for sc in corps_keys:
                        if len(base_orders) >= MAX_ORDERS:
                            break
                        cid = enc["corps"][sc]["corps_id"]
                        cy, cx = divmod(int(enc["corps"][sc]["pos"]), w)
                        valid_goals = [g for g in goals if legal[sc, g]]
                        cands: list[list[dict]] = [[]]
                        for g in valid_goals:
                            cands.append([{"c": cid, "mode": "press", "target": g}])
                            cands.append([{"c": cid, "mode": "march", "target": g}])
                        if valid_goals:
                            nearest_g = min(
                                valid_goals,
                                key=lambda g: abs(divmod(g, w)[0] - cy) + abs(divmod(g, w)[1] - cx),
                            )
                            cands.append([{"c": cid, "mode": "screen", "target": nearest_g}])
                        cands.append([{"c": cid, "mode": "hold"}])
                        cands.append([{"c": cid, "mode": "rally"}])
                        plans = [base_orders + c for c in cands]
                        fits, st = _eval_candidate_plans(
                            vec,
                            snap,
                            site,
                            seed,
                            side,
                            plans,
                            rollout_policy=policy,
                            future_review_turns=future_revs,
                            policy_seed=policy_seed,
                            init_mem=mem,
                        )
                        total_sims += len(plans)
                        total_sim_turns += st
                        best_i = int(np.argmax([f["fit"] for f in fits]))
                        if best_i > 0 and fits[best_i]["fit"] > fits[0]["fit"] + 0.05:
                            base_orders = plans[best_i]
                            base_fit = fits[best_i]
                        elif base_fit is None:
                            base_fit = fits[0]

                    # Mode-consistency gate: keep policy opening unless coord ascent clearly beats it
                    if pol_best_orders is not None and pol_best_fit is not None and base_fit is not None:
                        pol_good = float(pol_best_fit["reward"]) >= 0.0 and not bool(pol_best_fit["collapsed"])
                        margin_req = 1.0 if pol_good else 0.05
                        if base_fit["fit"] > pol_best_fit["fit"] + margin_req:
                            chosen_orders = base_orders
                        else:
                            chosen_orders = pol_best_orders
                    else:
                        chosen_orders = base_orders
            else:
                # Mid-game policy-anchored DAgger search
                anchor_orders: list[dict] = []
                anchor_fit: dict | None = None
                skip_mid = False

                if policy is not None:
                    pol_det = _greedy_policy_orders(policy, obs, enc, state)
                    anchor_orders = pol_det
                    probe_plans = [pol_det] if not pol_det else [pol_det, []]
                    afits, ast = _eval_candidate_plans(
                        vec,
                        snap,
                        site,
                        seed,
                        side,
                        probe_plans,
                        rollout_policy=policy,
                        future_review_turns=future_revs,
                        policy_seed=policy_seed,
                        init_mem=mem,
                    )
                    total_sims += len(probe_plans)
                    total_sim_turns += ast
                    anchor_fit = afits[0]
                    if _is_clean_win(anchor_fit, min_margin=2.0):
                        skip_mid = True
                        early_accepts += 1

                if skip_mid:
                    chosen_orders = anchor_orders
                else:
                    goals = [int(g["i"]) for g in obs["goals"]]
                    unowned_goals = [int(g["i"]) for g in obs["goals"] if int(g.get("owner", -1)) != side]
                    corps_keys = list(enc["corps"].keys())
                    units = {u["id"]: u for u in obs["units"]}
                    corps_info = []
                    for sc in corps_keys:
                        c = obs["corps"][sc]
                        mems = [units[u] for u in c["ids"] if u in units]
                        fat = float(np.mean([u["fatigue"] for u in mems])) if mems else 0.0
                        cur = c["pending"] or c["order"]
                        corps_info.append((sc, c["id"], fat, cur["mode"], cur.get("target", -1)))

                    pop: list[list[dict]] = [anchor_orders]
                    seen_keys = {_plan_key(anchor_orders)}

                    def _add_p(p: list[dict]) -> None:
                        p = p[:MAX_ORDERS]
                        k = _plan_key(p)
                        if k not in seen_keys:
                            seen_keys.add(k)
                            pop.append(p)

                    _add_p([])
                    if policy is not None:
                        for p in _propose_from_policy(
                            policy,
                            obs,
                            enc,
                            state,
                            min(6, pop_size - 2),
                            rng,
                            temps=(0.7, 0.9, 1.1, 1.3),
                        ):
                            _add_p(p)
                        if anchor_orders:
                            for _ in range(3):
                                _add_p(_mutate_plan(anchor_orders, obs, enc, legal, rng))

                    # Fatigue-aware rest / rally for tired pressing corps
                    tired_press = [ci for ci in corps_info if ci[3] in ("press", "march") and ci[2] >= 18.0]
                    if tired_press:
                        by_fat = sorted(tired_press, key=lambda x: -x[2])
                        _add_p([{"c": ci[1], "mode": "hold"} for ci in by_fat[:MAX_ORDERS]])
                        _add_p([{"c": ci[1], "mode": "rally"} for ci in by_fat[:MAX_ORDERS]])
                        _add_p([{"c": ci[1], "mode": "hold"} for ci in by_fat[:2]])
                        _add_p([{"c": ci[1], "mode": "rally"} for ci in by_fat[:2]])

                    # Resume attack for rested holding/rallying/reserve corps
                    resting = [ci for ci in corps_info if ci[3] in ("hold", "rally", "reserve")]
                    if resting:
                        target_pool = unowned_goals if unowned_goals else goals
                        for m_res in ("press", "march"):
                            p_res = []
                            for sc, cid, _fat, _cm, ct in sorted(resting, key=lambda x: x[2])[:MAX_ORDERS]:
                                vg = [g for g in target_pool if legal[sc, g]] or [g for g in goals if legal[sc, g]]
                                if vg:
                                    tgt = ct if (ct in vg) else int(rng.choice(vg))
                                    p_res.append({"c": cid, "mode": m_res, "target": tgt})
                            if p_res:
                                _add_p(p_res)

                    # Redirect active corps toward unowned public objectives
                    if unowned_goals and corps_keys:
                        for m_red in ("press", "march"):
                            p_red = []
                            for sc, cid, fat, _cm, _ct in sorted(corps_info, key=lambda x: x[2])[:MAX_ORDERS]:
                                vg = [g for g in unowned_goals if legal[sc, g]]
                                if vg and fat < 45.0:
                                    p_red.append({"c": cid, "mode": m_red, "target": int(rng.choice(vg))})
                            if p_red:
                                _add_p(p_red)

                    # Fill remaining budget with legal public-goal / rest / rally bundles
                    att = 0
                    while len(pop) < pop_size and att < pop_size * 4:
                        att += 1
                        if not corps_keys:
                            break
                        n_o = int(rng.integers(1, min(MAX_ORDERS, len(corps_keys)) + 1))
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

                    # Skip re-evaluating index 0 if we already evaluated anchor_orders above
                    if anchor_fit is not None and len(pop) > 1:
                        rest_fits, st = _eval_candidate_plans(
                            vec,
                            snap,
                            site,
                            seed,
                            side,
                            pop[1:],
                            rollout_policy=policy,
                            future_review_turns=future_revs,
                            policy_seed=policy_seed,
                            init_mem=mem,
                        )
                        total_sims += len(pop) - 1
                        total_sim_turns += st
                        fits = [anchor_fit] + rest_fits
                    else:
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

                    best_i = int(np.argmax([f["fit"] for f in fits]))
                    anchor_good = float(fits[0]["reward"]) >= 0.0 and not bool(fits[0]["collapsed"])
                    margin_req = 1.0 if anchor_good else 0.05
                    chosen_orders = pop[best_i] if (best_i > 0 and fits[best_i]["fit"] > fits[0]["fit"] + margin_req) else pop[0]

            if turn == 1:
                ordered_on_t1 = {int(o["c"]) for o in chosen_orders}
            if chosen_orders:
                active_reviews += 1

            vec.slots[0].site, vec.slots[0].side, vec.slots[0].seed = site, side, seed
            vec.slots[0].env.restore(snap, side=side)
            act = encode_staff_action(obs, enc, chosen_orders, state, dur_idx=0)
            raw_steps.append(
                {
                    "turn": turn,
                    "state": state,
                    "actions": act,
                    "is_review": True,
                    "has_orders": bool(chosen_orders),
                }
            )
            sr = vec._step_one(0, chosen_orders, "staff")
        else:
            # On Iter >= 2, execute the current neural policy on-policy between review turns
            # (true DAgger state visitation matching deployment!), but ONLY record quiet STOP
            # turns — never amplify unverified off-review policy orders as supervised targets.
            if policy is not None:
                pol_orders = _greedy_policy_orders(policy, obs, enc, state)
                if (not pol_orders) and (turn % quiet_stop_stride == 0):
                    act = np.zeros(3 * MAX_ORDERS + 1, dtype=np.int64)
                    raw_steps.append(
                        {
                            "turn": turn,
                            "state": state,
                            "actions": act,
                            "is_review": False,
                            "has_orders": False,
                        }
                    )
                sr = vec._step_one(0, pol_orders, "staff")
            else:
                if turn % quiet_stop_stride == 0:
                    act = np.zeros(3 * MAX_ORDERS + 1, dtype=np.int64)
                    raw_steps.append(
                        {
                            "turn": turn,
                            "state": state,
                            "actions": act,
                            "is_review": False,
                            "has_orders": False,
                        }
                    )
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

    # Strict quality weighting: wins and non-collapsing draws only (never dilute with losses!)
    if rew > 0.0 and not coll:
        seat_boost = 4.0 if ((site == "waterloo" and side == 0) or site == "austerlitz") else 2.5
        ep_weight = seat_boost * (1.0 + 0.05 * float(np.clip(margin, 0.0, 8.0)))
    elif rew == 0.0 and not coll:
        ep_weight = 1.5
    else:
        ep_weight = 0.0

    examples: list[dict] = []
    # Pack raw steps so caller can also apply per-seat survival fallback if ep_weight == 0
    for st in raw_steps:
        open_boost = 2.0 if int(st["turn"]) in (1, 2) and bool(st["has_orders"]) else 1.0
        examples.append(
            {
                "state": _pack_state(st["state"]),
                "actions": st["actions"],
                "ret": rew,
                "margin": margin / 8.0,
                "collapse": float(coll),
                "weight": (float(ep_weight) if ep_weight > 0.0 else 0.4) * open_boost,
                "has_orders": bool(st["has_orders"]),
                "turn": int(st["turn"]),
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
        "early_accepts": early_accepts,
        "ep_weight": round(ep_weight, 4),
        "kept_examples": len(examples) if ep_weight > 0.0 else 0,
        "sims": total_sims,
        "sim_turns": total_sim_turns,
    }
    return (examples if ep_weight > 0.0 else []), ep_stat, (examples if (ep_weight == 0.0 and not coll) else [])


def distill_exit_v5(
    model: GrandPlanPolicy,
    examples: list[dict],
    *,
    current_iter: int = 1,
    recency_decay: float = 0.85,
    stop_weight_cap: float = 1.40,
    iter_ref_model: GrandPlanPolicy | None = None,
    iter_kl_coef: float = 0.0,
    epochs: int = 14,
    min_opt_steps: int = 240,
    batch_size: int = 64,
    lr: float = 8e-4,
    weight_decay: float = 1.5e-3,
    seed: int = 42,
) -> list[dict]:
    """True joint-MLE, stop-balanced, recency-weighted, KL-stabilized distillation into GrandPlanPolicy.

    Uses un-normalized joint plan log-likelihood (scaled by constant 1/3) rather than
    dividing per-example by active factor count, which otherwise biases actor_0 ~12x toward STOP.
    """
    if not examples:
        return []
    dev = next(model.parameters()).device
    use_kl = iter_ref_model is not None and iter_kl_coef > 0.0
    if iter_ref_model is not None:
        iter_ref_model.eval()

    # Compute effective per-example weights with recency decay and active/STOP gradient balancing
    raw_w = np.empty(len(examples), dtype=np.float64)
    is_active = np.empty(len(examples), dtype=bool)
    for idx, row in enumerate(examples):
        age = max(0, current_iter - int(row.get("iter", current_iter)))
        raw_w[idx] = float(row["weight"]) * (recency_decay ** age)
        is_active[idx] = bool(row.get("has_orders", int(row["actions"][0]) > 0))

    active_sum = float(raw_w[is_active].sum())
    stop_sum = float(raw_w[~is_active].sum())
    if active_sum > 0.0 and stop_sum > stop_weight_cap * active_sum:
        stop_scale = (stop_weight_cap * active_sum) / stop_sum
        raw_w[~is_active] *= stop_scale
    eff_w = raw_w / max(float(raw_w.mean()), 1e-6)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed * 997 + 31)
    n = len(examples)
    n_chunks = max(1, math.ceil(n / batch_size))
    eff_epochs = max(epochs, min(28, math.ceil(min_opt_steps / n_chunks))) if min_opt_steps > 0 else epochs
    hist = []

    for ep in range(1, eff_epochs + 1):
        t0 = time.monotonic()
        frac = (ep - 1) / max(eff_epochs - 1, 1)
        lr_now = (0.1 * lr) + 0.5 * (0.9 * lr) * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        model.train()
        nlls, vfs, auxs, kls = [], [], [], []
        perm = torch.randperm(n, generator=gen)
        for idxs in perm.tensor_split(n_chunks):
            idx_list = idxs.tolist()
            batch = [examples[j] for j in idx_list]
            x = batch_states([_unpack_state(row["state"]) for row in batch], dev)
            actions = torch.from_numpy(np.stack([row["actions"] for row in batch])).to(dev)
            ret = torch.tensor([row["ret"] for row in batch], device=dev, dtype=torch.float32)
            margin = torch.tensor([row["margin"] for row in batch], device=dev, dtype=torch.float32)
            collapse = torch.tensor([row["collapse"] for row in batch], device=dev, dtype=torch.float32)
            collapse_smooth = collapse * 0.96 + 0.02
            w_batch = torch.tensor([eff_w[j] for j in idx_list], device=dev, dtype=torch.float32)
            w_norm = w_batch / w_batch.mean().clamp_min(1e-6)

            out = model(x, False, actions=actions, return_dists=use_kl)
            valid = out["factor_valid"]
            # True joint-MLE plan NLL (constant 1/3 scale preserves exact MLE calibration on STOP vs ACT)
            per_ex_nll = -(out["factor_logp"] * valid).sum(dim=1) / 3.0
            nll = (per_ex_nll * w_norm).mean()
            vf = F.mse_loss(out["value"], ret)
            aux = F.smooth_l1_loss(out["margin"], margin) + F.binary_cross_entropy_with_logits(
                out["collapse"], collapse_smooth
            )

            kl_loss = torch.zeros((), device=dev)
            if use_kl:
                with torch.no_grad():
                    ref_out = iter_ref_model(x, False, actions=actions, return_dists=True)
                kl_factors = []
                for f_idx, (lp_r, lp_n) in enumerate(zip(ref_out["dists"], out["dists"], strict=True)):
                    if lp_r is None:
                        continue
                    p_r = lp_r.exp()
                    kl_f = (p_r * (lp_r.clamp_min(-100.0) - lp_n.clamp_min(-100.0))).sum(dim=-1)
                    kl_factors.append(kl_f * valid[:, f_idx])
                per_ex_kl = torch.stack(kl_factors, dim=1).sum(dim=1) / 3.0
                kl_mask = torch.tensor([row.get("kl_mask", 1.0) for row in batch], device=dev, dtype=torch.float32)
                if float(kl_mask.sum().item()) > 0.0:
                    kl_loss = (per_ex_kl * kl_mask).sum() / kl_mask.sum().clamp_min(1.0)

            loss = nll + 0.5 * vf + 0.25 * aux + iter_kl_coef * kl_loss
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


def run_exit_v5(
    out_dir: Path,
    *,
    n_iters: int = 4,
    seeds_per_iter: int = 10,
    iter_seed_schedule: tuple[int, ...] | None = None,
    train_start: int = 110101,
    width: int = 32,
    pop_size: int = 24,
    distill_epochs: int = 14,
    min_opt_steps: int = 240,
    lr: float = 8e-4,
    iter_kl_coef: float = 0.0,
    stop_weight_cap: float = 1.40,
    recency_decay: float = 0.85,
    fresh_distill: bool = True,
    seed: int = 42,
    val_seeds: list[int] | None = None,
    device: str = "mps",
    init_ckpt: Path | None = None,
    n_workers: int = 12,
    quiet_stop_stride: int = 4,
    review_turns: tuple[int, ...] | None = None,
    min_interrupt_gap: int = 12,
    select_metric: str = "stoch",
    ppo_updates: int = 0,
    ppo_train_start: int | None = None,
    ppo_kl_start: float = 0.08,
    ppo_kl_end: float = 0.03,
    ppo_ent_coef: float = 0.001,
    ppo_lr_start: float = 6e-5,
    ppo_lr_end: float = 1e-5,
    resume: bool = False,
    tag: str = "v5_exit_pure",
) -> dict:
    """Run Grand ExIt v5 (mode-consistent DAgger-ExIt + optional demo-free KL-PPO refinement)."""
    if n_workers < len(JOBS):
        raise ValueError(f"n_workers ({n_workers}) must be >= len(JOBS) ({len(JOBS)})")
    if select_metric not in ("stoch", "det"):
        raise ValueError("select_metric must be 'stoch' or 'det'")
    seed_schedule = (
        tuple(int(x) for x in iter_seed_schedule)
        if iter_seed_schedule is not None
        else tuple([seeds_per_iter] * n_iters)
    )
    if not seed_schedule or any(x < 1 for x in seed_schedule):
        raise ValueError("seed schedule must have >= 1 iteration and >= 1 seed per iteration")
    n_iters = len(seed_schedule)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not resume and ((out_dir / "final.pt").exists() or (out_dir / "summary.json").exists()):
        raise FileExistsError(f"Choose a fresh output directory for {out_dir}")

    val_list = list(val_seeds) if val_seeds is not None else list(DEV_EVAL_SEEDS[:8])
    total_train_seeds = sum(seed_schedule)
    train_seed_list = list(range(train_start, train_start + total_train_seeds))
    for sd in train_seed_list:
        validate_seed(sd, training=True)

    panels: dict[str, list[int]] = {
        "v5_exit_train": train_seed_list,
        "v5_val": val_list,
        "v5_locked_test": list(LOCKED_TEST_SEEDS),
    }
    if ppo_updates > 0:
        if ppo_train_start is None:
            ppo_train_start = train_seed_list[-1] + 100
        ppo_seed_list = list(range(ppo_train_start, ppo_train_start + ppo_updates * 2))
        for sd in ppo_seed_list:
            validate_seed(sd, training=True)
        panels["v5_ppo_train"] = ppo_seed_list
    assert_disjoint_panels(**panels)

    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")
    torch.manual_seed(seed)
    model = GrandPlanPolicy(width=width).to(dev)
    init_sha: str | None = None
    is_imitation = init_ckpt is not None
    if init_ckpt is not None:
        blob = torch.load(init_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(blob["model"])
        init_sha = hashlib.sha256(Path(init_ckpt).read_bytes()).hexdigest()

    config = {
        "tag": tag,
        "version": "v5",
        "arm": "waypoint-turn",
        "is_imitation_control": is_imitation,
        "n_iters": n_iters,
        "seeds_per_iter": seeds_per_iter,
        "iter_seed_schedule": list(seed_schedule),
        "train_start": train_start,
        "train_seed_range": [train_seed_list[0], train_seed_list[-1]],
        "dev_seeds": val_list,
        "width": width,
        "pop_size": pop_size,
        "distill_epochs": distill_epochs,
        "lr": lr,
        "iter_kl_coef": iter_kl_coef,
        "stop_weight_cap": stop_weight_cap,
        "recency_decay": recency_decay,
        "fresh_distill": fresh_distill,
        "seed": seed,
        "device": str(dev),
        "init_ckpt": str(init_ckpt) if init_ckpt else None,
        "init_weights_sha256": init_sha,
        "select_metric": select_metric,
        "quiet_stop_stride": quiet_stop_stride,
        "review_turns": list(V5_REVIEW_TURNS if review_turns is None else review_turns),
        "ppo_updates": ppo_updates,
        "ppo_train_start": ppo_train_start if ppo_updates > 0 else None,
    }

    t0 = time.monotonic()
    rng = np.random.default_rng(seed * 6151 + 29)
    replay_buffer: list[dict] = []
    seats_with_wins: set[tuple[str, int]] = set()
    history: list[dict] = []
    cum_sims = 0
    cum_sim_turns = 0
    cum_searched_games = 0
    best_val_stoch = -1.0
    best_val_det = -1.0
    best_val_score = -1.0
    best_val_iter = 0
    seed_cursor = 0
    start_iter = 1
    prior_seconds = 0.0
    init_stoch: dict | None = None
    init_det: dict | None = None

    state_file = out_dir / "checkpoint_state.json"
    if resume and state_file.exists():
        st_saved = json.loads(state_file.read_text())
        start_iter = int(st_saved["completed_iter"]) + 1
        cum_sims = int(st_saved["cum_sims"])
        cum_sim_turns = int(st_saved["cum_sim_turns"])
        cum_searched_games = int(st_saved["cum_searched_games"])
        best_val_stoch = float(st_saved["best_val_stoch"])
        best_val_det = float(st_saved["best_val_det"])
        best_val_score = float(st_saved["best_val_score"])
        best_val_iter = int(st_saved["best_val_iter"])
        seed_cursor = int(st_saved["seed_cursor"])
        seats_with_wins = {(str(s), int(p)) for s, p in st_saved["seats_with_wins"]}
        history = list(st_saved["history"])
        init_stoch = st_saved["init_val_stoch"]
        init_det = st_saved["init_val_det"]
        prior_seconds = float(st_saved.get("elapsed_seconds", 0.0))
        prev_ckpt = out_dir / f"iter_{start_iter - 1}.pt"
        model.load_state_dict(torch.load(prev_ckpt, map_location=dev, weights_only=False)["model"])
        if (out_dir / "replay_buffer.pt").exists():
            loaded_buf = torch.load(out_dir / "replay_buffer.pt", map_location="cpu", weights_only=False)
            rev_set_cfg = set(config["review_turns"])
            replay_buffer = [
                r for r in loaded_buf if (not r.get("has_orders", False)) or (int(r.get("turn", -1)) in rev_set_cfg)
            ]
        rng = np.random.default_rng(seed * 6151 + 29 + start_iter * 1009)
        print(
            f"[{tag}] RESUMED from iter={start_iter - 1} (clean buf={len(replay_buffer)}, "
            f"cum_sims={cum_sims:,}, cum_sim_turns={cum_sim_turns:,})",
            flush=True,
        )

    with VecGrandEnv(n_workers) as vec:
        if init_stoch is None or init_det is None:
            init_stoch = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False)
            init_det = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False)
            best_val_stoch = init_stoch["score"]
            best_val_det = init_det["score"]
            best_val_score = init_stoch["score"] if select_metric == "stoch" else init_det["score"]
            for fname in ("best_val.pt", "best_val_stoch.pt", "best_val_det.pt"):
                torch.save({"config": {**config, "selected_iter": 0}, "model": model.state_dict()}, out_dir / fname)
            print(
                f"[{tag}] init val stoch={init_stoch['score']:.4f} ({_fmt_sites(init_stoch)}) | "
                f"det={init_det['score']:.4f} ({_fmt_sites(init_det)})",
                flush=True,
            )

        for it in range(start_iter, n_iters + 1):
            t_it = time.monotonic()
            search_pol = None if (it == 1 and init_ckpt is None) else copy.deepcopy(model).to("cpu").eval()
            iter_ref = None if (it == 1 and init_ckpt is None) else copy.deepcopy(model).to(dev).eval()
            if iter_ref is not None:
                for p in iter_ref.parameters():
                    p.requires_grad_(False)

            it_n_seeds = seed_schedule[it - 1]
            it_seeds = train_seed_list[seed_cursor : seed_cursor + it_n_seeds]
            seed_cursor += it_n_seeds
            jobs = [(site, sd, side) for sd in it_seeds for site, side in JOBS]

            it_stats = []
            new_examples = 0
            fallback_by_seat: dict[tuple[str, int], tuple[float, list[dict]]] = {}
            for site, sd, side in jobs:
                ex, st, fb_ex = search_episode_v5(
                    vec,
                    site,
                    sd,
                    side,
                    policy=search_pol,
                    rng=rng,
                    review_turns=review_turns,
                    pop_size=pop_size,
                    quiet_stop_stride=quiet_stop_stride,
                    policy_seed=seed * 31 + it,
                    min_interrupt_gap=min_interrupt_gap,
                )
                if ex:
                    seats_with_wins.add((site, side))
                    for row in ex:
                        row["iter"] = it
                    replay_buffer.extend(ex)
                    new_examples += len(ex)
                elif fb_ex:
                    cur_best = fallback_by_seat.get((site, side))
                    if cur_best is None or st["margin"] > cur_best[0]:
                        fallback_by_seat[(site, side)] = (st["margin"], fb_ex)
                cum_sims += st["sims"]
                cum_sim_turns += st["sim_turns"]
                cum_searched_games += 1
                it_stats.append(st)

            # Seat-survival fallback only for seats with zero wins/draws across all iterations so far
            fallback_added = 0
            for seat_key, (_m, fb_ex) in fallback_by_seat.items():
                if seat_key not in seats_with_wins:
                    for row in fb_ex:
                        row["iter"] = it
                    replay_buffer.extend(fb_ex)
                    new_examples += len(fb_ex)
                    fallback_added += 1

            t_search = time.monotonic() - t_it
            search_win = float(np.mean([(s["reward"] + 1.0) / 2.0 for s in it_stats]))
            search_margin = float(np.mean([s["margin"] for s in it_stats]))
            kept_eps = sum(1 for s in it_stats if s["ep_weight"] > 0.0)
            tot_early = sum(s["early_accepts"] for s in it_stats)
            active_frac = (
                sum(1 for r in replay_buffer if r.get("has_orders", False)) / max(len(replay_buffer), 1)
            )

            seat_parts = []
            search_by_seat: dict[str, float] = {}
            for s_name in ("waterloo", "austerlitz", "leipzig"):
                vals = []
                for p_side in (0, 1):
                    ss = [s for s in it_stats if s["site"] == s_name and s["side"] == p_side]
                    sc_v = float(np.mean([(s["reward"] + 1.0) / 2.0 for s in ss])) if ss else 0.0
                    search_by_seat[f"{s_name}_s{p_side}"] = round(sc_v, 4)
                    vals.append(f"{sc_v:.2f}")
                seat_parts.append(f"{s_name[0].upper()}={'/' .join(vals)}")

            print(
                f"[{tag}] iter={it}/{n_iters} SEARCH {len(it_stats)}g in {t_search/60:.1f}m | "
                f"search={search_win:.3f}(m={search_margin:+.2f}) ({' '.join(seat_parts)}) "
                f"kept={kept_eps}/{len(it_stats)} fb={fallback_added} early_acc={tot_early} "
                f"buf={len(replay_buffer)}(act={active_frac:.2f}) cum_sims={cum_sims} turns={cum_sim_turns}",
                flush=True,
            )

            t_d = time.monotonic()
            torch.save(replay_buffer, out_dir / "replay_buffer.pt")
            if fresh_distill and init_ckpt is None:
                # Re-distill cleanly from fresh weights on the cumulative buffer to prevent
                # early-iteration overfitting while keeping iter-to-iter evaluation unbiased.
                torch.manual_seed(seed + it * 101)
                model = GrandPlanPolicy(width=width).to(dev)
                eff_ref = None
                eff_kl = 0.0
                eff_lr = lr
            else:
                eff_ref = iter_ref
                eff_kl = iter_kl_coef if iter_ref is not None else 0.0
                eff_lr = lr * (0.80 ** (it - 1))
            d_hist = distill_exit_v5(
                model,
                replay_buffer,
                current_iter=it,
                recency_decay=recency_decay,
                stop_weight_cap=stop_weight_cap,
                iter_ref_model=eff_ref,
                iter_kl_coef=eff_kl,
                epochs=distill_epochs,
                min_opt_steps=min_opt_steps,
                lr=eff_lr,
                seed=seed + it * 17,
            )
            t_dist = time.monotonic() - t_d

            ev_stoch = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=False, vec=vec, include_per_game=False)
            ev_det = evaluate_vs_staff(model, "waypoint-turn", val_list, deterministic=True, vec=vec, include_per_game=False)
            if ev_stoch["score"] >= best_val_stoch:
                best_val_stoch = ev_stoch["score"]
                torch.save({"config": {**config, "selected_iter": it}, "model": model.state_dict()}, out_dir / "best_val_stoch.pt")
            if ev_det["score"] >= best_val_det:
                best_val_det = ev_det["score"]
                torch.save({"config": {**config, "selected_iter": it}, "model": model.state_dict()}, out_dir / "best_val_det.pt")
            sel_score = ev_stoch["score"] if select_metric == "stoch" else ev_det["score"]
            if sel_score >= best_val_score:
                best_val_score = sel_score
                best_val_iter = it
                torch.save({"config": {**config, "selected_iter": it}, "model": model.state_dict()}, out_dir / "best_val.pt")
            torch.save({"config": {**config, "iter": it}, "model": model.state_dict()}, out_dir / f"iter_{it}.pt")

            row = {
                "iter": it,
                "searched_games": len(it_stats),
                "cum_searched_games": cum_searched_games,
                "cum_sims": cum_sims,
                "cum_sim_turns": cum_sim_turns,
                "search_score": round(search_win, 4),
                "search_margin": round(search_margin, 3),
                "search_by_seat": search_by_seat,
                "kept_episodes": kept_eps,
                "early_accepts": tot_early,
                "buffer_size": len(replay_buffer),
                "buffer_active_frac": round(active_frac, 4),
                "search_sec": round(t_search, 2),
                "distill_sec": round(t_dist, 2),
                "distill_final_nll": d_hist[-1]["nll"] if d_hist else None,
                "distill_final_kl": d_hist[-1]["kl_loss"] if d_hist else None,
                "val_stoch": ev_stoch,
                "val_det": ev_det,
            }
            history.append(row)
            state_file.write_text(
                json.dumps(
                    {
                        "completed_iter": it,
                        "cum_sims": cum_sims,
                        "cum_sim_turns": cum_sim_turns,
                        "cum_searched_games": cum_searched_games,
                        "best_val_stoch": best_val_stoch,
                        "best_val_det": best_val_det,
                        "best_val_score": best_val_score,
                        "best_val_iter": best_val_iter,
                        "seed_cursor": seed_cursor,
                        "seats_with_wins": sorted([list(x) for x in seats_with_wins]),
                        "init_val_stoch": init_stoch,
                        "init_val_det": init_det,
                        "history": history,
                        "elapsed_seconds": round(prior_seconds + (time.monotonic() - t0), 2),
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            print(
                f"[{tag}] iter={it}/{n_iters} NEURAL VAL (0 search!) | "
                f"stoch={ev_stoch['score']:.4f} ({_fmt_sites(ev_stoch, per_side=True)}) "
                f"org={ev_stoch['lost_org_rate']:.2f} stop={ev_stoch['stop_rate']:.2f} ord={ev_stoch['orders_per_turn']:.2f} | "
                f"det={ev_det['score']:.4f} ({_fmt_sites(ev_det, per_side=True)}) "
                f"org={ev_det['lost_org_rate']:.2f} stop={ev_det['stop_rate']:.2f} | "
                f"dist={t_dist:.1f}s nll={row['distill_final_nll']}",
                flush=True,
            )

    final_path = out_dir / "final.pt"
    torch.save({"config": config, "model": model.state_dict()}, final_path)
    best_path = out_dir / "best_val.pt"

    ppo_summary: dict | None = None
    if ppo_updates > 0:
        ppo_out = out_dir / "ppo_refine"
        print(
            f"[{tag}] Starting Stage A2 Demo-Free KL-PPO refinement ({ppo_updates} updates from {best_path.name})...",
            flush=True,
        )
        ppo_summary = train_v31(
            ppo_out,
            "waypoint-turn",
            updates=ppo_updates,
            seeds_per_update=2,
            width=width,
            epochs=3,
            batch_size=128,
            lr_start=ppo_lr_start,
            lr_end=ppo_lr_end,
            ent_coef=ppo_ent_coef,
            pbrs_coef=0.10,
            margin_coef=0.25,
            sp_start=0.0,
            sp_end=0.0,
            minibatches_per_epoch=8,
            eval_every=max(1, min(10, ppo_updates)),
            val_seeds=val_list,
            seed=seed,
            train_start=int(ppo_train_start),
            device=device,
            init_ckpt=best_path,
            kl_coef_start=ppo_kl_start,
            kl_coef_end=ppo_kl_end,
            tag=f"{tag}_ppo",
        )

    summary = {
        "config": config,
        "params": sum(p.numel() for p in model.parameters()),
        "engine_sha256": engine_sha256(),
        "weights_sha256": hashlib.sha256(final_path.read_bytes()).hexdigest(),
        "best_val_weights_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
        "best_val_iter": best_val_iter,
        "best_val_score": best_val_score,
        "best_val_stoch": best_val_stoch,
        "best_val_det": best_val_det,
        "cum_searched_games": cum_searched_games,
        "cum_sims": cum_sims,
        "cum_sim_turns": cum_sim_turns,
        "init_val_stoch": init_stoch,
        "init_val_det": init_det,
        "history": history,
        "ppo_refine_summary": {
            "best_val_score": ppo_summary["best_val_score"],
            "best_val_update": ppo_summary["best_val_update"],
            "total_games": int(ppo_summary["history"][-1]["episodes_so_far"]) if ppo_summary["history"] else 0,
            "total_decisions": int(sum(int(h["train_decisions"]) for h in ppo_summary["history"])),
            "final_val_score": ppo_summary["evaluation"]["score"] if ppo_summary.get("evaluation") else None,
            "best_val_weights_sha256": ppo_summary["best_val_weights_sha256"],
        }
        if ppo_summary is not None
        else None,
        "seconds": round(prior_seconds + (time.monotonic() - t0), 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        f"[{tag}] DONE in {summary['seconds']/60:.1f}m | best_val={best_val_score:.4f} "
        f"(stoch={best_val_stoch:.4f}, det={best_val_det:.4f}) @ iter {best_val_iter} | "
        f"cum_sims={cum_sims:,} cum_sim_turns={cum_sim_turns:,}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--seeds-per-iter", type=int, default=10)
    p.add_argument("--iter-seed-schedule", type=str, default=None, help="Comma-separated seeds per iter, e.g. 4,8,12,14")
    p.add_argument("--train-start", type=int, default=110101)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--pop-size", type=int, default=24)
    p.add_argument("--distill-epochs", type=int, default=14)
    p.add_argument("--min-opt-steps", type=int, default=240)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--iter-kl-coef", type=float, default=0.0)
    p.add_argument("--stop-weight-cap", type=float, default=1.40)
    p.add_argument("--recency-decay", type=float, default=0.85)
    p.add_argument("--no-fresh-distill", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--quiet-stride", type=int, default=4)
    p.add_argument("--select-metric", choices=("stoch", "det"), default="stoch")
    p.add_argument("--ppo-updates", type=int, default=0)
    p.add_argument("--ppo-train-start", type=int, default=None)
    p.add_argument("--ppo-kl-start", type=float, default=0.08)
    p.add_argument("--ppo-kl-end", type=float, default=0.03)
    p.add_argument("--ppo-ent-coef", type=float, default=0.001)
    p.add_argument("--ppo-lr-start", type=float, default=6e-5)
    p.add_argument("--ppo-lr-end", type=float, default=1e-5)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tag", type=str, default="v5_exit_pure")
    args = p.parse_args()
    sched = tuple(int(x) for x in args.iter_seed_schedule.split(",")) if args.iter_seed_schedule else None
    run_exit_v5(
        args.out,
        n_iters=args.iters,
        seeds_per_iter=args.seeds_per_iter,
        iter_seed_schedule=sched,
        train_start=args.train_start,
        width=args.width,
        pop_size=args.pop_size,
        distill_epochs=args.distill_epochs,
        min_opt_steps=args.min_opt_steps,
        lr=args.lr,
        iter_kl_coef=args.iter_kl_coef,
        stop_weight_cap=args.stop_weight_cap,
        recency_decay=args.recency_decay,
        fresh_distill=not args.no_fresh_distill,
        seed=args.seed,
        device=args.device,
        init_ckpt=args.init_ckpt,
        n_workers=args.workers,
        quiet_stop_stride=args.quiet_stride,
        select_metric=args.select_metric,
        ppo_updates=args.ppo_updates,
        ppo_train_start=args.ppo_train_start,
        ppo_kl_start=args.ppo_kl_start,
        ppo_kl_end=args.ppo_kl_end,
        ppo_ent_coef=args.ppo_ent_coef,
        ppo_lr_start=args.ppo_lr_start,
        ppo_lr_end=args.ppo_lr_end,
        resume=args.resume,
        tag=args.tag,
    )
