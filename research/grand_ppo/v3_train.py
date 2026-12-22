"""Grand PPO v3.1 trainer: per-factor clipped PPO, normalized entropy, PFSP, KL-BC anchor, and holdout eval."""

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

from research.independent.evaluate import bootstrap_ci
from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    GRAND_PPO_TRAIN_START,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)

from .model import GrandSpatialActorCritic
from .obs import SITES, build_orders_multi
from .plans import (
    BELIEF_HISTORY_MODES,
    DURATIONS,
    MAX_ORDERS,
    GrandPlanPolicy,
    GrandRecurrentPlanPolicy,
    PlanMemory,
    batch_states,
    decision_state,
    public_potential_v3,
)
from .train import _sample_isolated, act_batch
from .v3 import ARMS, JOBS, TRAIN_STOP, finish_episode, validate_seed
from .vec_env import VecGrandEnv


def _site_slot(site: str) -> int:
    """Deterministic site index: exact SITES.index(site) for historical maps, CRC hash for procedural sites."""
    if site in SITES:
        return SITES.index(site)
    return 100 + (zlib.crc32(site.encode("utf-8")) % 899)


def _sync_cpu_copy(src: GrandPlanPolicy, dst: GrandPlanPolicy) -> None:
    with torch.no_grad():
        for p_dst, p_src in zip(dst.parameters(), src.parameters(), strict=True):
            p_dst.copy_(p_src.detach().cpu())


def _finish_episode_v31(
    steps: list[dict],
    result: dict,
    *,
    gamma: float = 1.0,
    lam: float = 0.995,
    pbrs: float = 0.10,
    margin_coef: float = 0.25,
    collapse_penalty: float = 0.25,
) -> None:
    """Finite-horizon Semi-Markov GAE with undiscounted monotone outcome + exact PBRS.

    Uses gamma=1.0 on finite-horizon campaigns (<=144 turns) so discounting never rewards
    stalling/turtling to delay a loss or collapsing early. Overrides margin on army collapse
    (where engine scores 0-0) so collapsed losses are strictly worse than any standing loss:
        collapsed loss = -1 - margin_coef - collapse_penalty
        < standing loss in [-1 - margin_coef, -1 + margin_coef]
        < draw in [-margin_coef, +margin_coef] < win.
    """
    coll = bool(result["collapsed"])
    eff_margin = -8.0 if coll else float(result["margin"])
    margin_norm = float(np.clip(eff_margin / 8.0, -1.0, 1.0))
    terminal_r = float(result["reward"]) + float(margin_coef) * margin_norm - (
        float(collapse_penalty) if coll else 0.0
    )
    next_turn = int(result["turns"]) + 1
    next_value = next_phi = gae = 0.0
    for step in reversed(steps):
        elapsed = next_turn - int(step["turn"])
        terminal = next_turn == int(result["turns"]) + 1
        reward = terminal_r * (gamma ** (elapsed - 1)) if terminal else 0.0
        reward += pbrs * ((gamma**elapsed) * next_phi - float(step["phi"]))
        delta = reward + (gamma**elapsed) * next_value - float(step["value"])
        gae = delta + ((gamma * lam) ** elapsed) * gae
        step.update(
            advantage=gae,
            ret=float(step["value"]) + gae,
            site=str(result["site"]),
            side=int(result["side"]),
            vs_staff=bool(result.get("vs_staff", True)),
            margin=float(result["margin"]) / 8.0,
            collapse=float(result["collapsed"]),
        )
        next_turn, next_value, next_phi = int(step["turn"]), float(step["value"]), float(step["phi"])


@torch.no_grad()
def play_episodes(
    vec: VecGrandEnv,
    cpu_model: GrandPlanPolicy,
    arm: str,
    seeds: list[int],
    *,
    training: bool,
    policy_seed: int = 101,
    deterministic: bool = False,
    opp_specs: list[tuple[int | None, GrandPlanPolicy | None]] | None = None,
    opp_policy_seed: int = 202,
    opp_deterministic: bool = False,
    pbrs_coef: float = 0.10,
    margin_coef: float = 0.25,
    belief_mode: str = "intact",
    scramble_seed: int = 707,
    jobs_override: list[tuple[str, int]] | None = None,
    explicit_jobs: list[tuple[str, int, int]] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run `len(seeds) * len(JOBS)` full campaigns in parallel on CPU with optional pinned PFSP opponents."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    if belief_mode not in BELIEF_HISTORY_MODES:
        raise ValueError(f"Unknown belief_mode {belief_mode!r}")
    if explicit_jobs is not None:
        job_list = list(explicit_jobs)
        for _site, sd, _side in job_list:
            validate_seed(sd, training=training)
    else:
        for sd in seeds:
            validate_seed(sd, training=training)
        active_jobs = JOBS if jobs_override is None else jobs_override
        job_list = [(site, sd, side) for sd in seeds for site, side in active_jobs]

    persistent = arm.endswith("-plan")
    waypoints = arm.startswith("waypoint-")
    use_belief = isinstance(cpu_model, GrandRecurrentPlanPolicy)
    cpu_model.eval()

    n_games = len(job_list)
    if vec.n_envs < n_games:
        raise ValueError(f"VecGrandEnv has {vec.n_envs} slots, need {n_games}")
    if opp_specs is None:
        opp_specs = [(None, None)] * n_games
    if len(opp_specs) != n_games:
        raise ValueError("opp_specs length must match number of games")

    # Reset the first n_games slots cleanly (pad remaining slots harmlessly if vec.n_envs > n_games)
    reset_sites = [j[0] for j in job_list]
    reset_seeds = [j[1] for j in job_list]
    reset_sides = [j[2] for j in job_list]
    while len(reset_sites) < vec.n_envs:
        reset_sites.append(job_list[0][0])
        reset_seeds.append(job_list[0][1])
        reset_sides.append(job_list[0][2])
    encs, opp_encs = vec.reset_all(reset_sites, reset_seeds, reset_sides)

    memories = [PlanMemory() for _ in range(n_games)]
    opp_memories = [PlanMemory() for _ in range(n_games)]
    paths: list[list[dict]] = [[] for _ in range(n_games)]
    records = [
        {
            "decisions": 0,
            "empty_turns": 0,
            "orders": 0,
            "targeted": 0,
            "objectives": 0,
            "repeats": 0,
            "review_intervals": [0] * len(DURATIONS),
            "opponent_id": opp_specs[i][0],
            "vs_staff": opp_specs[i][1] is None,
        }
        for i in range(n_games)
    ]
    live = list(range(n_games))

    while live:
        review, states = [], []
        orders: dict[int, list[dict]] = {i: [] for i in live}
        for i in live:
            obs = vec.slots[i].obs
            history = memories[i].observe(obs, encs[i])
            if obs["turn"] >= memories[i].review_at:
                review.append(i)
                if use_belief:
                    s_rng = (
                        np.random.default_rng(
                            scramble_seed * 100003
                            + vec.slots[i].seed * 97
                            + _site_slot(vec.slots[i].site) * 13
                            + vec.slots[i].side * 7
                            + int(obs["turn"])
                        )
                        if belief_mode == "scrambled_past"
                        else None
                    )
                    b_seq, b_len = memories[i].belief_window(mode=belief_mode, rng=s_rng)
                    states.append(
                        decision_state(obs, encs[i], history, waypoints, belief_seq=b_seq, belief_len=b_len)
                    )
                else:
                    states.append(decision_state(obs, encs[i], history, waypoints))

        if review:
            slots = [
                SimpleNamespace(
                    seed=vec.slots[i].seed * len(SITES) + _site_slot(vec.slots[i].site),
                    obs=vec.slots[i].obs,
                )
                for i in review
            ]

            def sample_fn(logits, k, factor, slots=slots):
                return _sample_isolated(
                    logits,
                    deterministic=deterministic,
                    policy_seed=policy_seed,
                    slots=slots,
                    step_k=k,
                    factor=factor,
                )

            out = cpu_model(batch_states(states, torch.device("cpu")), persistent, sample=sample_fn)
            actions = out["actions"].numpy()
            flps = out["factor_logp"].numpy()
            fvals = out["factor_valid"].numpy()
            vals = out["value"].tolist()
            for j, i in enumerate(review):
                obs = vec.slots[i].obs
                pick = actions[j]
                actors, modes, targets = pick[:-1].reshape(MAX_ORDERS, 3).T
                orders[i] = build_orders_multi(obs, encs[i]["corps"], actors, modes, targets)
                memories[i].review_at = obs["turn"] + (DURATIONS[int(pick[-1])] if persistent else 1)
                records[i]["decisions"] += 1
                records[i]["review_intervals"][int(pick[-1]) if persistent else 0] += 1
                current = {c["id"]: c["pending"] or c["order"] for c in obs["corps"]}
                for order in orders[i]:
                    old = current[order["c"]]
                    if (old["mode"], old.get("target", -1)) == (order["mode"], order.get("target", -1)):
                        records[i]["repeats"] += 1
                if training:
                    paths[i].append(
                        {
                            "state": states[j],
                            "actions": pick.copy(),
                            "factor_logp": flps[j].copy(),
                            "factor_valid": fvals[j].copy(),
                            "value": float(vals[j]),
                            "phi": public_potential_v3(obs, encs[i]),
                            "turn": int(obs["turn"]),
                        }
                    )

        # Compute opponent orders (staff or pinned frozen snapshot)
        opps: dict[int, object] = {}
        opp_by_model: dict[int, list[tuple[int, dict]]] = {}
        opp_model_lookup: dict[int, GrandPlanPolicy] = {}
        for i in live:
            oid, omod = opp_specs[i]
            if omod is None:
                opps[i] = "staff"
            elif hasattr(omod, "decide_orders"):
                opps[i] = omod.decide_orders(vec.slots[i].opp_obs, opp_encs[i])
            else:
                opps[i] = []
                o_obs = vec.slots[i].opp_obs
                o_hist = opp_memories[i].observe(o_obs, opp_encs[i])
                if o_obs["turn"] >= opp_memories[i].review_at:
                    key = id(omod)
                    opp_model_lookup[key] = omod
                    if isinstance(omod, GrandRecurrentPlanPolicy):
                        ob_seq, ob_len = opp_memories[i].belief_window(mode="intact")
                        o_st = decision_state(
                            o_obs, opp_encs[i], o_hist, waypoints, belief_seq=ob_seq, belief_len=ob_len
                        )
                    else:
                        o_st = decision_state(o_obs, opp_encs[i], o_hist, waypoints)
                    opp_by_model.setdefault(key, []).append((i, o_st))

        for key, items in opp_by_model.items():
            omod = opp_model_lookup[key]
            o_ids = [it[0] for it in items]
            o_states = [it[1] for it in items]
            o_slots = [
                SimpleNamespace(
                    seed=vec.slots[i].seed * len(SITES) + _site_slot(vec.slots[i].site),
                    obs=vec.slots[i].opp_obs,
                )
                for i in o_ids
            ]

            def opp_sample_fn(logits, k, factor, slots=o_slots):
                return _sample_isolated(
                    logits,
                    deterministic=opp_deterministic,
                    policy_seed=opp_policy_seed,
                    slots=slots,
                    step_k=k,
                    factor=factor,
                )

            o_out = omod(batch_states(o_states, torch.device("cpu")), persistent, sample=opp_sample_fn)
            o_acts = o_out["actions"].numpy()
            for j, i in enumerate(o_ids):
                o_obs = vec.slots[i].opp_obs
                pick = o_acts[j]
                actors, modes, targets = pick[:-1].reshape(MAX_ORDERS, 3).T
                opps[i] = build_orders_multi(o_obs, opp_encs[i]["corps"], actors, modes, targets)
                opp_memories[i].review_at = o_obs["turn"] + (DURATIONS[int(pick[-1])] if persistent else 1)

        futures = {i: vec._pool.submit(vec._step_one, i, orders[i], opps[i]) for i in live}
        live = []
        for i, fut in futures.items():
            res = fut.result()
            rec = records[i]
            goals = {g["i"] for g in vec.slots[i].obs["goals"]}
            if not training:
                rec.setdefault("order_counts", []).append(len(orders[i]))
            rec["empty_turns"] += int(not orders[i])
            rec["orders"] += len(orders[i])
            rec["targeted"] += sum("target" in o for o in orders[i])
            rec["objectives"] += sum(o.get("target") in goals for o in orders[i])
            if res["done"]:
                rec.update(res["info"], interrupts=memories[i].interrupts)
                if training:
                    _finish_episode_v31(paths[i], rec, pbrs=pbrs_coef, margin_coef=margin_coef)
            else:
                encs[i] = res["enc"]
                opp_encs[i] = res["enc_opp"]
                live.append(i)

    return [step for path in paths for step in path], records


def update_per_factor(
    model: GrandPlanPolicy,
    optimizer: torch.optim.Optimizer,
    arm: str,
    steps: list[dict],
    generator: torch.Generator,
    *,
    ref_model: GrandPlanPolicy | None = None,
    kl_coef: float = 0.0,
    epochs: int = 3,
    batch_size: int = 128,
    minibatches_per_epoch: int | None = 8,
    ent_coef: float = 0.015,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    aux_coef: float = 0.25,
) -> dict[str, float]:
    """Per-factor clipped PPO with normalized per-factor entropy and optional analytical forward KL to ref_model."""
    device = next(model.parameters()).device
    persistent = arm.endswith("-plan")
    use_kl = ref_model is not None and kl_coef > 0.0

    # Stratum-level advantage standardization by (site, side, vs_staff) prevents easier seats or
    # self-play episodes from drowning out hard seats like Waterloo France and Austerlitz.
    advantages = np.array([s["advantage"] for s in steps], dtype=np.float32)
    strata: dict[tuple, list[int]] = {}
    for idx, s in enumerate(steps):
        key = (s.get("site", ""), int(s["side"]), bool(s.get("vs_staff", True)))
        strata.setdefault(key, []).append(idx)
    for idxs_s in strata.values():
        arr = np.array(idxs_s, dtype=np.int64)
        if len(arr) > 1:
            sub = advantages[arr]
            std = float(sub.std())
            advantages[arr] = (sub - float(sub.mean())) / (std + 1e-8) if std > 1e-7 else 0.0
        else:
            advantages[arr] = 0.0

    model.train()
    if ref_model is not None:
        ref_model.eval()

    pg_vals, vf_vals, aux_vals, ent_vals, kl_vals, clip_fracs = [], [], [], [], [], []
    n = len(steps)
    if minibatches_per_epoch is not None:
        n_chunks = max(1, min(int(minibatches_per_epoch), n))
    else:
        n_chunks = max(1, math.ceil(n / batch_size))

    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for idxs in perm.tensor_split(n_chunks):
            idx_list = idxs.tolist()
            batch = [steps[j] for j in idx_list]
            x = batch_states([row["state"] for row in batch], device)
            actions = torch.from_numpy(np.stack([row["actions"] for row in batch])).to(device)
            old_flp = torch.from_numpy(np.stack([row["factor_logp"] for row in batch])).to(device)
            adv = torch.from_numpy(advantages[idxs.numpy()]).to(device)
            ret = torch.tensor([row["ret"] for row in batch], device=device, dtype=torch.float32)
            margin = torch.tensor([row["margin"] for row in batch], device=device, dtype=torch.float32)
            collapse = torch.tensor([row["collapse"] for row in batch], device=device, dtype=torch.float32)

            out = model(x, persistent, actions=actions, return_dists=use_kl)
            valid = out["factor_valid"]
            denom = valid.sum(dim=1).clamp_min(1.0)

            ratio = (out["factor_logp"] - old_flp).clamp(-10.0, 10.0).exp()
            adv_f = adv[:, None]
            s1 = ratio * adv_f
            s2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_f
            pg_per_dec = -(torch.minimum(s1, s2) * valid).sum(dim=1) / denom
            pg = pg_per_dec.mean()

            ent_per_dec = (out["factor_norm_entropy"] * valid).sum(dim=1) / denom
            ent = ent_per_dec.mean()

            vf = F.mse_loss(out["value"], ret)
            aux = F.smooth_l1_loss(out["margin"], margin) + F.binary_cross_entropy_with_logits(
                out["collapse"], collapse
            )

            kl_loss = torch.zeros((), device=device)
            if use_kl:
                with torch.no_grad():
                    ref_out = ref_model(x, persistent, actions=actions, return_dists=True)
                kl_factors = []
                for f_idx, (lp_r, lp_n) in enumerate(zip(ref_out["dists"], out["dists"], strict=True)):
                    if lp_r is None:
                        continue
                    p_r = lp_r.exp()
                    kl_f = (p_r * (lp_r.clamp_min(-100.0) - lp_n.clamp_min(-100.0))).sum(dim=-1)
                    kl_factors.append(kl_f * valid[:, f_idx])
                kl_loss = (torch.stack(kl_factors, dim=1).sum(dim=1) / denom).mean()

            loss = pg + vf_coef * vf + aux_coef * aux - ent_coef * ent + kl_coef * kl_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

            with torch.no_grad():
                clipped = ((ratio - 1.0).abs() > clip_eps).float() * valid
                clip_fracs.append(float(clipped.sum().item() / valid.sum().clamp_min(1.0).item()))
            pg_vals.append(float(pg.item()))
            vf_vals.append(float(vf.item()))
            aux_vals.append(float(aux.item()))
            ent_vals.append(float(ent.item()))
            kl_vals.append(float(kl_loss.item()))

    return {
        "optimizer_steps": len(pg_vals),
        "pg_loss": round(float(np.mean(pg_vals)), 5),
        "vf_loss": round(float(np.mean(vf_vals)), 5),
        "aux_loss": round(float(np.mean(aux_vals)), 5),
        "norm_entropy": round(float(np.mean(ent_vals)), 4),
        "kl_loss": round(float(np.mean(kl_vals)), 5),
        "clip_frac": round(float(np.mean(clip_fracs)), 4),
    }


def summarize_records(records: list[dict], *, include_per_game: bool = True) -> dict:
    scores = [(r["reward"] + 1.0) / 2.0 for r in records]
    margins = [float(r["margin"]) for r in records]
    seeds = list(dict.fromkeys(int(r["seed"]) for r in records))
    by_seed_scores = [
        float(np.mean([(r["reward"] + 1.0) / 2.0 for r in records if int(r["seed"]) == sd]))
        for sd in seeds
    ]
    by_seed_margins = [
        float(np.mean([float(r["margin"]) for r in records if int(r["seed"]) == sd]))
        for sd in seeds
    ]

    by_site: dict[str, dict] = {}
    for site in SITES:
        sub = [r for r in records if r["site"] == site]
        if not sub:
            continue
        entry: dict[str, object] = {
            "score": round(float(np.mean([(r["reward"] + 1.0) / 2.0 for r in sub])), 4),
            "mean_margin": round(float(np.mean([float(r["margin"]) for r in sub])), 3),
            "lost_org_rate": round(float(np.mean([float(r["collapsed"]) for r in sub])), 4),
        }
        for side in (0, 1):
            ss = [r for r in sub if int(r["side"]) == side]
            if not ss:
                continue
            wins = sum(1 for r in ss if r["reward"] > 0)
            draws = sum(1 for r in ss if r["reward"] == 0)
            losses = sum(1 for r in ss if r["reward"] < 0)
            entry[f"side_{side}"] = {
                "games": len(ss),
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "score": round((wins + 0.5 * draws) / len(ss), 4),
                "mean_margin": round(float(np.mean([float(r["margin"]) for r in ss])), 3),
                "lost_org_rate": round(float(np.mean([float(r["collapsed"]) for r in ss])), 4),
            }
        by_site[site] = entry

    turns = sum(int(r["turns"]) for r in records)
    decisions = sum(int(r["decisions"]) for r in records)
    orders = sum(int(r["orders"]) for r in records)
    empty = sum(int(r["empty_turns"]) for r in records)
    targeted = sum(int(r["targeted"]) for r in records)
    objectives = sum(int(r["objectives"]) for r in records)
    out = {
        "games": len(records),
        "seeds": seeds,
        "turns": turns,
        "decisions": decisions,
        "score": round(float(np.mean(scores)), 4),
        "score_ci95_seed_clustered": [round(float(x), 4) for x in bootstrap_ci(by_seed_scores)]
        if len(by_seed_scores) >= 2
        else None,
        "mean_margin": round(float(np.mean(margins)), 3),
        "margin_ci95_seed_clustered": [round(float(x), 3) for x in bootstrap_ci(by_seed_margins)]
        if len(by_seed_margins) >= 2
        else None,
        "lost_org_rate": round(float(np.mean([float(r["collapsed"]) for r in records])), 4),
        "stop_rate": round(empty / max(turns, 1), 4),
        "orders_per_turn": round(orders / max(turns, 1), 4),
        "objective_hit_rate": round(objectives / max(targeted, 1), 4),
        "decisions_per_game": round(decisions / max(len(records), 1), 2),
        "by_site": by_site,
    }
    if include_per_game:
        out["per_game"] = records
    return out


def _fmt_sites(ev: dict, *, per_side: bool = False) -> str:
    parts = []
    for label, site in (("W", "waterloo"), ("A", "austerlitz"), ("L", "leipzig")):
        if site not in ev["by_site"]:
            continue
        s = ev["by_site"][site]
        if per_side:
            parts.append(f"{label}={s['side_0']['score']:.2f}/{s['side_1']['score']:.2f}")
        else:
            parts.append(f"{label}={s['score']:.3f}")
    return " ".join(parts)


@torch.no_grad()
def evaluate_vs_staff(
    model: GrandPlanPolicy,
    arm: str,
    seeds: list[int],
    *,
    policy_seed: int = 101,
    deterministic: bool = False,
    vec: VecGrandEnv | None = None,
    include_per_game: bool = True,
    belief_mode: str = "intact",
    scramble_seed: int = 707,
) -> dict:
    """Seat-swapped evaluation of a v3.1/v6 policy vs built-in staff with isolated RNGs."""
    cpu_copy = copy.deepcopy(model).to("cpu").eval()
    records: list[dict] = []
    use_vec = vec is not None and vec.n_envs >= len(JOBS)
    batch_n = 2 if (not use_vec or vec.n_envs >= 2 * len(JOBS)) else 1

    def _run_with(v: VecGrandEnv) -> None:
        for i in range(0, len(seeds), batch_n):
            chunk = seeds[i : i + batch_n]
            _, recs = play_episodes(
                v,
                cpu_copy,
                arm,
                chunk,
                training=False,
                policy_seed=policy_seed,
                deterministic=deterministic,
                belief_mode=belief_mode,
                scramble_seed=scramble_seed,
            )
            records.extend(recs)

    if use_vec:
        _run_with(vec)
    else:
        with VecGrandEnv(batch_n * len(JOBS)) as owned:
            _run_with(owned)

    return {
        "arm": arm,
        "deterministic": bool(deterministic),
        "policy_seed": int(policy_seed),
        "engine_sha256": engine_sha256(),
        **summarize_records(records, include_per_game=include_per_game),
    }


@torch.no_grad()
def evaluate_h2h_vs_v21(
    model_v3: GrandPlanPolicy,
    arm: str,
    v21_ckpt_path: Path,
    seeds: list[int],
    *,
    policy_seed: int = 101,
    opp_policy_seed: int = 202,
    deterministic_v3: bool = False,
    deterministic_v21: bool = False,
    belief_mode: str = "intact",
    scramble_seed: int = 707,
) -> dict:
    """Direct seat-swapped head-to-head match between a v3.1/v6 model and Grand PPO v2.1."""
    persistent = arm.endswith("-plan")
    waypoints = arm.startswith("waypoint-")
    use_belief = isinstance(model_v3, GrandRecurrentPlanPolicy)
    cpu_v3 = copy.deepcopy(model_v3).to("cpu").eval()

    blob = torch.load(v21_ckpt_path, map_location="cpu", weights_only=False)
    v21_width = int(blob.get("config", {}).get("width", 64))
    v21 = GrandSpatialActorCritic(width=v21_width).eval()
    v21.load_state_dict(blob["model"])
    v21_max_orders = int(blob.get("config", {}).get("max_orders", 4))

    records: list[dict] = []
    with VecGrandEnv(len(JOBS)) as vec:
        for sd in seeds:
            validate_seed(sd, training=False)
            encs, opp_encs = vec.reset_all(
                [s for s, _ in JOBS], [sd] * len(JOBS), [p for _, p in JOBS]
            )
            memories = [PlanMemory() for _ in JOBS]
            game_recs = [
                {
                    "decisions": 0,
                    "empty_turns": 0,
                    "orders": 0,
                    "targeted": 0,
                    "objectives": 0,
                    "repeats": 0,
                    "review_intervals": [0] * len(DURATIONS),
                }
                for _ in JOBS
            ]
            live = list(range(len(JOBS)))
            while live:
                review, states = [], []
                orders_v3: dict[int, list[dict]] = {i: [] for i in live}
                for i in live:
                    obs = vec.slots[i].obs
                    hist = memories[i].observe(obs, encs[i])
                    if obs["turn"] >= memories[i].review_at:
                        review.append(i)
                        if use_belief:
                            s_rng = (
                                np.random.default_rng(
                                    scramble_seed * 100003
                                    + sd * 97
                                    + _site_slot(vec.slots[i].site) * 13
                                    + vec.slots[i].side * 7
                                    + int(obs["turn"])
                                )
                                if belief_mode == "scrambled_past"
                                else None
                            )
                            b_seq, b_len = memories[i].belief_window(mode=belief_mode, rng=s_rng)
                            states.append(
                                decision_state(obs, encs[i], hist, waypoints, belief_seq=b_seq, belief_len=b_len)
                            )
                        else:
                            states.append(decision_state(obs, encs[i], hist, waypoints))
                if review:
                    slots = [
                        SimpleNamespace(
                            seed=sd * len(SITES) + _site_slot(vec.slots[i].site),
                            obs=vec.slots[i].obs,
                        )
                        for i in review
                    ]

                    def sample_fn(logits, k, factor, slots=slots):
                        return _sample_isolated(
                            logits,
                            deterministic=deterministic_v3,
                            policy_seed=policy_seed,
                            slots=slots,
                            step_k=k,
                            factor=factor,
                        )

                    out = cpu_v3(batch_states(states, torch.device("cpu")), persistent, sample=sample_fn)
                    acts = out["actions"].numpy()
                    for j, i in enumerate(review):
                        obs = vec.slots[i].obs
                        pick = acts[j]
                        actors, modes, targets = pick[:-1].reshape(MAX_ORDERS, 3).T
                        orders_v3[i] = build_orders_multi(obs, encs[i]["corps"], actors, modes, targets)
                        memories[i].review_at = obs["turn"] + (
                            DURATIONS[int(pick[-1])] if persistent else 1
                        )
                        game_recs[i]["decisions"] += 1
                        game_recs[i]["review_intervals"][int(pick[-1]) if persistent else 0] += 1

                # Opponent v2.1 plays on opp_obs / opp_encs (include site offset for map-independent RNG)
                opp_slots = [
                    SimpleNamespace(
                        obs=vec.slots[i].opp_obs,
                        routes=vec.slots[i].routes,
                        seed=sd * len(SITES) + _site_slot(vec.slots[i].site),
                    )
                    for i in live
                ]
                v21_act = act_batch(
                    v21,
                    [opp_encs[i] for i in live],
                    opp_slots,
                    torch.device("cpu"),
                    deterministic=deterministic_v21,
                    max_orders=v21_max_orders,
                    policy_seed=opp_policy_seed,
                    rollout_gen=None,
                )
                opp_orders = {i: v21_act["orders"][k] for k, i in enumerate(live)}

                futs = {i: vec._pool.submit(vec._step_one, i, orders_v3[i], opp_orders[i]) for i in live}
                live = []
                for i, fut in futs.items():
                    res = fut.result()
                    rec = game_recs[i]
                    goals = {g["i"] for g in vec.slots[i].obs["goals"]}
                    rec["empty_turns"] += int(not orders_v3[i])
                    rec["orders"] += len(orders_v3[i])
                    rec["targeted"] += sum("target" in o for o in orders_v3[i])
                    rec["objectives"] += sum(o.get("target") in goals for o in orders_v3[i])
                    if res["done"]:
                        rec.update(res["info"], interrupts=memories[i].interrupts)
                    else:
                        encs[i] = res["enc"]
                        opp_encs[i] = res["enc_opp"]
                        live.append(i)
            records.extend(game_recs)

    return {
        "arm": arm,
        "opponent": str(v21_ckpt_path.name),
        "deterministic_v3": deterministic_v3,
        "deterministic_v21": deterministic_v21,
        "engine_sha256": engine_sha256(),
        **summarize_records(records, include_per_game=False),
    }


def train_v31(
    out_dir: Path,
    arm: str,
    *,
    updates: int = 100,
    seeds_per_update: int = 2,
    width: int = 32,
    epochs: int = 3,
    batch_size: int = 128,
    lr_start: float = 3e-4,
    lr_end: float = 3e-5,
    ent_coef: float = 0.015,
    pbrs_coef: float = 0.10,
    margin_coef: float = 0.25,
    sp_start: float = 0.0,
    sp_end: float = 0.0,
    minibatches_per_epoch: int | None = 8,
    snapshot_every: int = 10,
    eval_every: int = 20,
    val_seeds: list[int] | None = None,
    seed: int = 42,
    train_start: int = 105001,
    device: str = "mps",
    init_ckpt: Path | None = None,
    kl_coef_start: float = 0.0,
    kl_coef_end: float = 0.0,
    recurrent: bool = False,
    belief_hidden: int = 64,
    belief_mode: str = "intact",
    belief_lr_mult: float = 1.0,
    eval_det_val: bool = False,
    opp_sampler=None,
    job_sampler=None,
    vec_factory=VecGrandEnv,
    proc_val_sites: tuple[str, ...] = (),
    proc_val_seeds: tuple[int, ...] = (82001, 82002),
    tag: str = "v3.1",
) -> dict:
    """Train Grand PPO v3.1/v6 with per-factor PPO, PFSP + staff curriculum, cosine LR, and best-val selection."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    if updates < 1 or seeds_per_update < 1:
        raise ValueError("updates and seeds_per_update must be >= 1")
    if belief_mode not in BELIEF_HISTORY_MODES:
        raise ValueError(f"Unknown belief_mode {belief_mode!r}")
    val_list = list(val_seeds) if val_seeds is not None else list(DEV_EVAL_SEEDS[:8])
    total_train_seeds = updates * seeds_per_update
    train_seed_list = list(range(train_start, train_start + total_train_seeds))
    for sd in train_seed_list:
        validate_seed(sd, training=True)
    assert_disjoint_panels(
        v31_train=train_seed_list,
        v31_val=val_list,
        v31_locked_test=LOCKED_TEST_SEEDS,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "final.pt").exists() or (out_dir / "summary.json").exists():
        raise FileExistsError(f"Choose a fresh output directory for {out_dir}")

    dev = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")
    torch.manual_seed(seed)
    model: GrandPlanPolicy = (
        GrandRecurrentPlanPolicy(width=width, belief_hidden=belief_hidden).to(dev)
        if recurrent
        else GrandPlanPolicy(width=width).to(dev)
    )
    ref_model: GrandPlanPolicy | None = None
    init_sha: str | None = None
    if init_ckpt is not None:
        blob = torch.load(init_ckpt, map_location=dev, weights_only=False)
        if recurrent and "belief_gru.weight_ih_l0" not in blob["model"]:
            model.load_markov_weights(blob["model"], zero_init_belief=True)
        else:
            model.load_state_dict(blob["model"])
        init_sha = hashlib.sha256(Path(init_ckpt).read_bytes()).hexdigest()
        if kl_coef_start > 0.0 or kl_coef_end > 0.0:
            ref_model = copy.deepcopy(model).to(dev).eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

    cpu_model = copy.deepcopy(model).to("cpu").eval()
    if recurrent and belief_lr_mult != 1.0:
        base_params = [p for n, p in model.named_parameters() if not n.startswith("belief_")]
        belief_params = [p for n, p in model.named_parameters() if n.startswith("belief_")]
        optimizer = torch.optim.AdamW(
            [
                {"params": base_params, "lr": lr_start, "lr_mult": 1.0},
                {"params": belief_params, "lr": lr_start * belief_lr_mult, "lr_mult": float(belief_lr_mult)},
            ],
            eps=1e-5,
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": lr_start, "lr_mult": 1.0}],
            eps=1e-5,
            weight_decay=1e-4,
        )
    shuffle_gen = torch.Generator().manual_seed(seed * 1009 + 53)
    pfsp_rng = np.random.default_rng(seed * 7919 + 17)

    config = {
        "tag": tag,
        "arm": arm,
        "updates": updates,
        "seeds_per_update": seeds_per_update,
        "width": width,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr_start": lr_start,
        "lr_end": lr_end,
        "ent_coef": ent_coef,
        "pbrs_coef": pbrs_coef,
        "margin_coef": margin_coef,
        "sp_start": sp_start,
        "sp_end": sp_end,
        "minibatches_per_epoch": minibatches_per_epoch,
        "eval_every": eval_every,
        "seed": seed,
        "train_start": train_start,
        "train_seed_range": [train_seed_list[0], train_seed_list[-1]],
        "dev_seeds": val_list,
        "device": str(dev),
        "init_ckpt": str(init_ckpt) if init_ckpt else None,
        "init_weights_sha256": init_sha,
        "kl_coef_start": kl_coef_start,
        "kl_coef_end": kl_coef_end,
        "recurrent": bool(recurrent),
        "belief_hidden": int(belief_hidden) if recurrent else None,
        "belief_mode": belief_mode if recurrent else None,
        "belief_lr_mult": float(belief_lr_mult) if recurrent else None,
        "eval_policy_seed": 101,
        "max_orders": MAX_ORDERS,
        "intervals": list(DURATIONS),
    }

    # PFSP opponent pool (CPU copies)
    pool: dict[int, GrandPlanPolicy] = {}
    pool_wins: dict[int, float] = {}
    pool_games: dict[int, float] = {}
    next_snap_id = 0

    def add_snapshot() -> None:
        nonlocal next_snap_id
        snap = copy.deepcopy(cpu_model).eval()
        pool[next_snap_id] = snap
        pool_wins[next_snap_id] = 1.0
        pool_games[next_snap_id] = 2.0
        next_snap_id += 1
        while len(pool) > 8:
            evict = sorted(pool.keys())[1] if len(pool) > 1 else sorted(pool.keys())[0]
            del pool[evict], pool_wins[evict], pool_games[evict]

    if sp_start > 0.0 or sp_end > 0.0:
        add_snapshot()

    def sample_opp(sp_prob: float) -> tuple[int | None, GrandPlanPolicy | None]:
        if not pool or pfsp_rng.random() >= sp_prob:
            return None, None
        oids = sorted(pool.keys())
        wrs = np.array([pool_wins[k] / max(pool_games[k], 1.0) for k in oids], dtype=np.float64)
        weights = (1.0 - np.clip(wrs, 0.05, 0.95)) ** 1.5
        probs = weights / weights.sum()
        chosen = int(pfsp_rng.choice(oids, p=probs))
        return chosen, pool[chosen]

    n_envs = seeds_per_update * len(JOBS)
    t0 = time.monotonic()
    history: list[dict] = []
    best_val_score = -1.0
    best_val_update = 0
    best_val_det_score = -1.0
    best_val_det_update = 0
    best_combined_score = -1.0
    best_combined_update = 0

    with vec_factory(n_envs) as vec:
        init_eval = evaluate_vs_staff(
            model, arm, val_list, vec=vec, include_per_game=False, belief_mode=belief_mode
        )
        best_val_score = init_eval["score"]
        best_val_update = 0
        torch.save(
            {"config": {**config, "selected_update": 0}, "model": model.state_dict()},
            out_dir / "best_val.pt",
        )
        if eval_det_val:
            init_det = evaluate_vs_staff(
                model, arm, val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode=belief_mode
            )
            best_val_det_score = init_det["score"]
            best_val_det_update = 0
            torch.save(
                {"config": {**config, "selected_update": 0}, "model": model.state_dict()},
                out_dir / "best_val_det.pt",
            )
        init_proc_str = ""
        if proc_val_sites:
            from .v8_proc import evaluate_vs_staff_sites

            init_pv = evaluate_vs_staff_sites(
                model, arm, proc_val_sites, list(proc_val_seeds), deterministic=False, belief_mode=belief_mode, vec=vec
            )
            best_combined_score = 0.5 * (init_eval["score"] + init_pv["score"])
            best_combined_update = 0
            torch.save(
                {"config": {**config, "selected_update": 0}, "model": model.state_dict()},
                out_dir / "best_combined.pt",
            )
            init_proc_str = f" | proc_val={init_pv['score']:.4f} comb={best_combined_score:.4f}"
        print(
            f"[{tag}:{arm}] init val={init_eval['score']:.4f} "
            f"({_fmt_sites(init_eval)}) "
            f"lost_org={init_eval['lost_org_rate']:.3f} obj={init_eval['objective_hit_rate']:.3f}"
            + (f" | det={init_det['score']:.4f} org={init_det['lost_org_rate']:.3f}" if eval_det_val else "")
            + init_proc_str,
            flush=True,
        )

        for u in range(1, updates + 1):
            t_u = time.monotonic()
            frac = (u - 1) / max(updates - 1, 1)
            lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))
            sp_prob = sp_start + (sp_end - sp_start) * frac
            kl_now = kl_coef_start + (kl_coef_end - kl_coef_start) * frac

            _sync_cpu_copy(model, cpu_model)
            u_seeds = train_seed_list[(u - 1) * seeds_per_update : u * seeds_per_update]
            if opp_sampler is not None:
                opp_specs = [opp_sampler(u, env_i, pfsp_rng) for env_i in range(n_envs)]
            else:
                opp_specs = [sample_opp(sp_prob) for _ in range(n_envs)]
            exp_jobs = job_sampler(u, u_seeds, pfsp_rng) if job_sampler is not None else None

            steps, recs = play_episodes(
                vec,
                cpu_model,
                arm,
                u_seeds,
                training=True,
                policy_seed=seed * 13 + u,
                opp_specs=opp_specs,
                opp_policy_seed=seed * 29 + u,
                pbrs_coef=pbrs_coef,
                margin_coef=margin_coef,
                belief_mode=belief_mode,
                explicit_jobs=exp_jobs,
            )
            for rec in recs:
                oid = rec["opponent_id"]
                if oid is not None and oid in pool:
                    pool_wins[oid] += (rec["reward"] + 1.0) / 2.0
                    pool_games[oid] += 1.0

            upd_metrics = update_per_factor(
                model,
                optimizer,
                arm,
                steps,
                shuffle_gen,
                ref_model=ref_model,
                kl_coef=kl_now,
                epochs=epochs,
                batch_size=batch_size,
                minibatches_per_epoch=minibatches_per_epoch,
                ent_coef=ent_coef,
            )
            del steps

            if snapshot_every > 0 and (sp_start > 0.0 or sp_end > 0.0) and u % snapshot_every == 0:
                _sync_cpu_copy(model, cpu_model)
                add_snapshot()

            row = {
                "update": u,
                "episodes_so_far": u * n_envs,
                "lr": round(lr, 6),
                "sp_prob": round(sp_prob, 3),
                "kl_coef": round(kl_now, 5),
                "train_score": round(float(np.mean([(r["reward"] + 1.0) / 2.0 for r in recs])), 4),
                "train_decisions": sum(int(r["decisions"]) for r in recs),
                "sec": round(time.monotonic() - t_u, 2),
                **upd_metrics,
            }
            if isinstance(model, GrandRecurrentPlanPolicy):
                row["belief_ctx_norm"] = round(float(model.belief_to_ctx.weight.detach().norm().item()), 4)
                row["belief_corps_norm"] = round(float(model.belief_to_corps.weight.detach().norm().item()), 4)

            if (eval_every > 0 and u % eval_every == 0) or u == updates:
                ev = evaluate_vs_staff(
                    model, arm, val_list, vec=vec, include_per_game=(u == updates), belief_mode=belief_mode
                )
                row["val_eval"] = {k: v for k, v in ev.items() if k != "per_game"}
                if ev["score"] >= best_val_score:
                    best_val_score = ev["score"]
                    best_val_update = u
                    torch.save(
                        {"config": {**config, "selected_update": u}, "model": model.state_dict()},
                        out_dir / "best_val.pt",
                    )
                det_str = ""
                if eval_det_val:
                    ev_d = evaluate_vs_staff(
                        model, arm, val_list, deterministic=True, vec=vec, include_per_game=False, belief_mode=belief_mode
                    )
                    row["val_eval_det"] = ev_d
                    if ev_d["score"] >= best_val_det_score:
                        best_val_det_score = ev_d["score"]
                        best_val_det_update = u
                        torch.save(
                            {"config": {**config, "selected_update": u}, "model": model.state_dict()},
                            out_dir / "best_val_det.pt",
                        )
                    det_str = f" | det={ev_d['score']:.4f} ({_fmt_sites(ev_d, per_side=True)}) org={ev_d['lost_org_rate']:.2f}"
                proc_str = ""
                if proc_val_sites:
                    from .v8_proc import evaluate_vs_staff_sites

                    ev_p = evaluate_vs_staff_sites(
                        model, arm, proc_val_sites, list(proc_val_seeds), deterministic=False, belief_mode=belief_mode, vec=vec
                    )
                    row["proc_val_eval"] = {k: v for k, v in ev_p.items() if k != "per_game"}
                    comb = 0.5 * (ev["score"] + ev_p["score"])
                    if comb >= best_combined_score:
                        best_combined_score = comb
                        best_combined_update = u
                        torch.save(
                            {"config": {**config, "selected_update": u}, "model": model.state_dict()},
                            out_dir / "best_combined.pt",
                        )
                    proc_str = f" | pv={ev_p['score']:.4f} comb={comb:.4f}"
                print(
                    f"[{tag}:{arm}] upd={u}/{updates} ({row['episodes_so_far']}g) lr={lr:.5f} sp={sp_prob:.2f} "
                    f"val={ev['score']:.4f} ({_fmt_sites(ev, per_side=True)}) "
                    f"lost_org={ev['lost_org_rate']:.3f} stop={ev['stop_rate']:.2f} "
                    f"ent={row['norm_entropy']:.3f} kl={row['kl_loss']:.3f}{det_str}{proc_str} {row['sec']}s",
                    flush=True,
                )
                if u == updates:
                    final_eval = ev
            elif u % 10 == 0:
                print(
                    f"[{tag}:{arm}] upd={u}/{updates} ({row['episodes_so_far']}g) train={row['train_score']:.3f} "
                    f"dec={row['train_decisions']} pg={row['pg_loss']:.3f} vf={row['vf_loss']:.3f} "
                    f"ent={row['norm_entropy']:.3f} clip={row['clip_frac']:.3f} {row['sec']}s",
                    flush=True,
                )
            history.append(row)

    final_path = out_dir / "final.pt"
    torch.save({"config": config, "model": model.state_dict()}, final_path)
    best_path = out_dir / "best_val.pt"
    summary = {
        "config": config,
        "params": sum(p.numel() for p in model.parameters()),
        "engine_sha256": engine_sha256(),
        "weights_sha256": hashlib.sha256(final_path.read_bytes()).hexdigest(),
        "best_val_weights_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
        "best_val_update": best_val_update,
        "best_val_score": best_val_score,
        "best_val_det_update": best_val_det_update if eval_det_val else None,
        "best_val_det_score": best_val_det_score if eval_det_val else None,
        "best_combined_update": best_combined_update if proc_val_sites else None,
        "best_combined_score": round(best_combined_score, 4) if proc_val_sites else None,
        "init_val_eval": init_eval,
        "evaluation": final_eval,
        "history": history,
        "seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        f"[{tag}:{arm}] DONE in {summary['seconds']/60:.1f}m | best_val={best_val_score:.4f} @ u{best_val_update} | final_val={final_eval['score']:.4f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=(*ARMS, "all"), default="waypoint-plan")
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--seeds-per-update", type=int, default=2)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr-start", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=3e-5)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--pbrs-coef", type=float, default=0.10)
    p.add_argument("--margin-coef", type=float, default=0.25)
    p.add_argument("--sp-start", type=float, default=0.0)
    p.add_argument("--sp-end", type=float, default=0.0)
    p.add_argument("--minibatches-per-epoch", type=int, default=8)
    p.add_argument("--snapshot-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-start", type=int, default=105001)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--kl-coef-start", type=float, default=0.0)
    p.add_argument("--kl-coef-end", type=float, default=0.0)
    p.add_argument("--recurrent", action="store_true")
    p.add_argument("--belief-hidden", type=int, default=64)
    p.add_argument("--belief-mode", choices=BELIEF_HISTORY_MODES, default="intact")
    p.add_argument("--eval-det-val", action="store_true")
    p.add_argument("--tag", type=str, default="v3.1")
    args = p.parse_args()
    arms = ARMS if args.arm == "all" else (args.arm,)
    for a in arms:
        train_v31(
            args.out / a if args.arm == "all" else args.out,
            a,
            updates=args.updates,
            seeds_per_update=args.seeds_per_update,
            width=args.width,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr_start=args.lr_start,
            lr_end=args.lr_end,
            ent_coef=args.ent_coef,
            pbrs_coef=args.pbrs_coef,
            margin_coef=args.margin_coef,
            sp_start=args.sp_start,
            sp_end=args.sp_end,
            minibatches_per_epoch=args.minibatches_per_epoch,
            snapshot_every=args.snapshot_every,
            eval_every=args.eval_every,
            seed=args.seed,
            train_start=args.train_start,
            device=args.device,
            init_ckpt=args.init_ckpt,
            kl_coef_start=args.kl_coef_start,
            kl_coef_end=args.kl_coef_end,
            recurrent=args.recurrent,
            belief_hidden=args.belief_hidden,
            belief_mode=args.belief_mode,
            eval_det_val=args.eval_det_val,
            tag=args.tag,
        )
