"""Batched PyTorch PPO + GAE + auxiliary outcome trainer for 64x64 Clausewitz II.

v2 upgrades:
  - Multi-order turn capacity (up to `max_orders=4` corps orders per turn while
    running the 64x64 UNet spatial trunk only ONCE per turn, eliminating the
    1-order/turn mobilization handicap vs. built-in `staff`).
  - PFSP (Prioritized Fictitious Self-Play) warm-start annealing into `staff` +
    historical snapshot pool so offensive seats (Waterloo France, Austerlitz)
    get balanced 50/50 win signal from update 1 instead of sparse-reward desert.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from research.independent.orders import UNTARGETED
from .model import GrandSpatialActorCritic
from .obs import (
    N_CELLS,
    N_GLOBAL_FEATURES,
    N_SPATIAL_CHANNELS,
    SITES,
    build_orders_multi,
)
from .vec_env import VecGrandEnv


def _target_mask_for(routes, region_id: int) -> np.ndarray:
    mask = np.zeros(N_CELLS, dtype=np.bool_)
    cells, _ = routes
    if region_id >= 0 and region_id in cells:
        mask[cells[region_id]] = True
    else:
        mask[:] = True
    return mask


@torch.no_grad()
def act_batch(
    model: GrandSpatialActorCritic,
    encs: list[dict],
    slots,
    device: torch.device,
    deterministic: bool = False,
    max_orders: int = 4,
):
    """Run spatial UNet once per turn and sample up to `max_orders` non-overlapping corps orders."""
    B = len(encs)
    K = max(1, int(max_orders))
    spatial = torch.from_numpy(np.stack([e["spatial"] for e in encs])).to(device)
    glob = torch.from_numpy(np.stack([e["glob"] for e in encs])).to(device)
    corps_pos = torch.from_numpy(np.stack([e["corps_pos"] for e in encs])).to(device)
    base_cmask = np.stack([e["corps_mask"] for e in encs]).copy()  # [B, 17]
    cmask_t = torch.from_numpy(base_cmask).to(device)

    out = model.forward_heads(spatial, glob, corps_pos, cmask_t)
    # Keep raw unmasked actor logits (re-masked per micro-step k)
    raw_ctx = out["ctx"]
    raw_d64 = out["d64"]
    raw_cfeats = out["c_feats"]
    base_actor_logits = out["actor_logits"]  # already -1e9 on initially invalid slots

    cur_cmask = base_cmask.copy()
    still_going = np.ones(B, dtype=np.bool_)

    actor_arr = np.zeros((B, K), dtype=np.int64)
    mode_arr = np.zeros((B, K), dtype=np.int64)
    target_arr = np.zeros((B, K), dtype=np.int64)
    step_valid = np.zeros((B, K), dtype=np.bool_)
    is_active = np.zeros((B, K), dtype=np.bool_)
    has_target = np.zeros((B, K), dtype=np.bool_)
    cmask_steps = np.zeros((B, K, 17), dtype=np.bool_)
    tmask_steps = np.zeros((B, K, N_CELLS), dtype=np.bool_)
    lpa_arr = np.zeros((B, K), dtype=np.float32)
    lpm_arr = np.zeros((B, K), dtype=np.float32)
    lpt_arr = np.zeros((B, K), dtype=np.float32)

    for k in range(K):
        cmask_steps[:, k] = cur_cmask
        step_valid[:, k] = still_going
        mask_k_t = torch.from_numpy(cur_cmask).to(device)
        a_logits_k = base_actor_logits.masked_fill(~mask_k_t, -1e9)
        actor_dist = Categorical(logits=a_logits_k)
        actor_k = a_logits_k.argmax(dim=-1) if deterministic else actor_dist.sample()
        lpa_k = actor_dist.log_prob(actor_k)

        mode_logits_k, target_logits_k = model.mode_and_target_logits(
            raw_ctx, raw_d64, raw_cfeats, actor_k
        )
        mode_dist = Categorical(logits=mode_logits_k)
        mode_k = mode_logits_k.argmax(dim=-1) if deterministic else mode_dist.sample()
        lpm_k = mode_dist.log_prob(mode_k)

        actor_np = actor_k.cpu().numpy()
        mode_np = mode_k.cpu().numpy()
        act_now = still_going & (actor_np > 0)
        t_masks = np.zeros((B, N_CELLS), dtype=np.bool_)
        has_t_now = np.zeros(B, dtype=np.bool_)

        for i in range(B):
            if act_now[i]:
                slot = int(actor_np[i]) - 1
                mode_name = slots[i].obs["modes"][int(mode_np[i])]
                if mode_name not in UNTARGETED:
                    has_t_now[i] = True
                    reg = int(encs[i]["corps_regions"][slot])
                    t_masks[i] = _target_mask_for(slots[i].routes, reg)
                else:
                    t_masks[i, 0] = True
                # Mask out chosen corps so it cannot be picked twice in the same turn
                cur_cmask[i, int(actor_np[i])] = False
            else:
                t_masks[i, 0] = True
                still_going[i] = False

        t_mask_t = torch.from_numpy(t_masks).to(device)
        masked_t_logits = target_logits_k.masked_fill(~t_mask_t, -1e9)
        target_dist = Categorical(logits=masked_t_logits)
        target_k = masked_t_logits.argmax(dim=-1) if deterministic else target_dist.sample()
        lpt_k = target_dist.log_prob(target_k)

        actor_arr[:, k] = actor_np
        mode_arr[:, k] = mode_np
        target_arr[:, k] = target_k.cpu().numpy()
        is_active[:, k] = act_now
        has_target[:, k] = has_t_now
        tmask_steps[:, k] = t_masks
        lpa_arr[:, k] = lpa_k.cpu().numpy()
        lpm_arr[:, k] = lpm_k.cpu().numpy()
        lpt_arr[:, k] = lpt_k.cpu().numpy()

    orders_list = [
        build_orders_multi(
            slots[i].obs,
            encs[i]["corps"],
            actor_arr[i].tolist(),
            mode_arr[i].tolist(),
            target_arr[i].tolist(),
        )
        for i in range(B)
    ]
    return dict(
        orders=orders_list,
        actor=actor_arr,
        mode=mode_arr,
        target=target_arr,
        step_valid=step_valid,
        is_active=is_active,
        has_target=has_target,
        cmask_steps=cmask_steps,
        tmask_steps=tmask_steps,
        logp_actor=lpa_arr,
        logp_mode=lpm_arr,
        logp_target=lpt_arr,
        value=out["value"].cpu().numpy(),
    )


def evaluate_vs_staff(
    model: GrandSpatialActorCritic,
    device: torch.device,
    sites: tuple[str, ...] = SITES,
    seeds: list[int] | None = None,
    n_envs: int = 12,
    max_orders: int = 4,
) -> dict:
    """Seat-swapped evaluation against built-in staff on held-out seeds across all sites."""
    model.eval()
    seeds = seeds or list(range(62001, 62009))
    jobs = [(site, seed, side) for site in sites for seed in seeds for side in (0, 1)]
    results = []

    with VecGrandEnv(min(n_envs, len(jobs))) as vec:
        idx = 0
        active_jobs = jobs[idx : idx + vec.n_envs]
        idx += len(active_jobs)
        encs, _ = vec.reset_all(
            [j[0] for j in active_jobs],
            [j[1] for j in active_jobs],
            [j[2] for j in active_jobs],
        )
        alive = [True] * vec.n_envs
        while any(alive):
            live_ids = [i for i, a in enumerate(alive) if a]
            live_encs = [encs[i] for i in live_ids]
            live_slots = [vec.slots[i] for i in live_ids]
            act = act_batch(model, live_encs, live_slots, device, deterministic=False, max_orders=max_orders)
            orders = [[] for _ in range(vec.n_envs)]
            opps = ["staff" for _ in range(vec.n_envs)]
            for k, env_i in enumerate(live_ids):
                orders[env_i] = act["orders"][k]
            futs = [
                vec._pool.submit(vec._step_one, env_i, orders[env_i], opps[env_i])
                for env_i in live_ids
            ]
            for env_i, fut in zip(live_ids, futs):
                res = fut.result()
                if res["done"]:
                    results.append(res["info"])
                    if idx < len(jobs):
                        site, seed, side = jobs[idx]
                        idx += 1
                        encs[env_i], _ = vec.reset_one(env_i, site, seed, side)
                    else:
                        alive[env_i] = False
                else:
                    encs[env_i] = res["enc"]

    summary: dict = {"total_games": len(results), "by_site": {}}
    for site in sites:
        sub = [r for r in results if r["site"] == site]
        by_side = {}
        for side in (0, 1):
            ss = [r for r in sub if r["side"] == side]
            wins = sum(1 for r in ss if r["reward"] > 0)
            draws = sum(1 for r in ss if r["reward"] == 0)
            losses = sum(1 for r in ss if r["reward"] < 0)
            score = (wins + 0.5 * draws) / max(len(ss), 1)
            by_side[f"side_{side}"] = dict(
                games=len(ss),
                wins=wins,
                draws=draws,
                losses=losses,
                score=round(score, 4),
                mean_margin=round(float(np.mean([r["margin"] for r in ss])), 3),
                collapse_rate=round(float(np.mean([r["collapsed"] for r in ss])), 4),
            )
        all_score = np.mean([1.0 if r["reward"] > 0 else 0.5 if r["reward"] == 0 else 0.0 for r in sub])
        summary["by_site"][site] = dict(
            score=round(float(all_score), 4),
            mean_margin=round(float(np.mean([r["margin"] for r in sub])), 3),
            **by_side,
        )
    overall = np.mean([1.0 if r["reward"] > 0 else 0.5 if r["reward"] == 0 else 0.0 for r in results])
    summary["overall_score"] = round(float(overall), 4)
    summary["overall_margin"] = round(float(np.mean([r["margin"] for r in results])), 3)
    return summary


def train(
    out_dir: Path,
    updates: int = 160,
    n_envs: int = 12,
    steps_per_update: int = 128,
    ppo_epochs: int = 4,
    minibatch_size: int = 256,
    lr: float = 3e-4,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.012,
    vf_coef: float = 0.5,
    aux_coef: float = 0.25,
    self_play_start: float = 0.65,
    self_play_end: float = 0.30,
    max_orders: int = 4,
    seed: int = 42,
    eval_seeds: int = 8,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = max(1, int(max_orders))
    print(f"[grand_ppo] device={device} n_envs={n_envs} updates={updates} max_orders={K}", flush=True)

    model = GrandSpatialActorCritic(width=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[grand_ppo] params={n_params:,}", flush=True)

    t0 = time.monotonic()
    eval_seed_list = list(range(62001, 62001 + eval_seeds))
    init_eval = evaluate_vs_staff(model, device, seeds=eval_seed_list, n_envs=n_envs, max_orders=K)
    print(
        f"[grand_ppo] init eval ({time.monotonic()-t0:.1f}s): overall={init_eval['overall_score']:.4f} "
        f"(W={init_eval['by_site']['waterloo']['score']:.3f} A={init_eval['by_site']['austerlitz']['score']:.3f} L={init_eval['by_site']['leipzig']['score']:.3f})",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    train_seed_counter = 60000
    # Seed PFSP opponent pool with initial snapshot so self-play works from update 1!
    init_snap = copy.deepcopy(model).eval()
    for p in init_snap.parameters():
        p.requires_grad_(False)
    opponent_pool: list[GrandSpatialActorCritic] = [init_snap]
    pool_wins: list[float] = [1.0]
    pool_games: list[float] = [2.0]
    history = []

    def next_env_cfg():
        nonlocal train_seed_counter
        train_seed_counter += 1
        site = SITES[train_seed_counter % len(SITES)]
        side = train_seed_counter % 2
        return site, train_seed_counter, side

    def pick_pfsp_idx() -> int:
        # PFSP: weight historical snapshots by (1 - wr)^2 so harder opponents get sampled more often
        wrs = np.array([w / max(g, 1.0) for w, g in zip(pool_wins, pool_games)], dtype=np.float64)
        weights = (1.0 - wrs + 0.15) ** 2
        probs = weights / weights.sum()
        return int(rng.choice(len(opponent_pool), p=probs))

    with VecGrandEnv(n_envs) as vec:
        init_cfgs = [next_env_cfg() for _ in range(n_envs)]
        encs, opp_encs = vec.reset_all(
            [c[0] for c in init_cfgs],
            [c[1] for c in init_cfgs],
            [c[2] for c in init_cfgs],
        )
        ep_returns_window: list[dict] = []

        for upd in range(1, updates + 1):
            t_u = time.monotonic()
            model.eval()
            T = steps_per_update
            frac = (upd - 1) / max(updates - 1, 1)
            sp_prob = self_play_start + frac * (self_play_end - self_play_start)
            use_sp = [bool(rng.random() < sp_prob) for _ in range(n_envs)]
            sp_idx = pick_pfsp_idx()
            sp_opp = opponent_pool[sp_idx]

            buf_spatial = np.zeros((T, n_envs, N_SPATIAL_CHANNELS, 64, 64), dtype=np.float32)
            buf_glob = np.zeros((T, n_envs, N_GLOBAL_FEATURES), dtype=np.float32)
            buf_cpos = np.zeros((T, n_envs, 16), dtype=np.int64)
            buf_cmask = np.zeros((T, n_envs, 17), dtype=np.bool_)
            buf_cmask_k = np.zeros((T, n_envs, K, 17), dtype=np.bool_)
            buf_actor = np.zeros((T, n_envs, K), dtype=np.int64)
            buf_mode = np.zeros((T, n_envs, K), dtype=np.int64)
            buf_target = np.zeros((T, n_envs, K), dtype=np.int64)
            buf_valid = np.zeros((T, n_envs, K), dtype=np.bool_)
            buf_active = np.zeros((T, n_envs, K), dtype=np.bool_)
            buf_hastgt = np.zeros((T, n_envs, K), dtype=np.bool_)
            buf_tmask = np.zeros((T, n_envs, K, N_CELLS), dtype=np.bool_)
            buf_logp_a = np.zeros((T, n_envs, K), dtype=np.float32)
            buf_logp_m = np.zeros((T, n_envs, K), dtype=np.float32)
            buf_logp_t = np.zeros((T, n_envs, K), dtype=np.float32)
            buf_val = np.zeros((T, n_envs), dtype=np.float32)
            buf_rew = np.zeros((T, n_envs), dtype=np.float32)
            buf_done = np.zeros((T, n_envs), dtype=np.float32)
            buf_aux_valid = np.zeros((T, n_envs), dtype=np.float32)
            buf_aux_margin = np.zeros((T, n_envs), dtype=np.float32)
            buf_aux_collapse = np.zeros((T, n_envs), dtype=np.float32)

            ep_step_indices: list[list[int]] = [[] for _ in range(n_envs)]

            for t in range(T):
                act = act_batch(model, encs, vec.slots, device, deterministic=False, max_orders=K)
                opps: list = ["staff"] * n_envs
                sp_ids = [i for i in range(n_envs) if use_sp[i]]
                if sp_ids:
                    opp_act = act_batch(
                        sp_opp,
                        [opp_encs[i] for i in sp_ids],
                        [type("S", (), dict(obs=vec.slots[i].opp_obs, routes=vec.slots[i].routes))() for i in sp_ids],
                        device,
                        deterministic=False,
                        max_orders=K,
                    )
                    for k_i, ei in enumerate(sp_ids):
                        opps[ei] = opp_act["orders"][k_i]

                for i in range(n_envs):
                    buf_spatial[t, i] = encs[i]["spatial"]
                    buf_glob[t, i] = encs[i]["glob"]
                    buf_cpos[t, i] = encs[i]["corps_pos"]
                    buf_cmask[t, i] = encs[i]["corps_mask"]
                    ep_step_indices[i].append(t)

                buf_cmask_k[t] = act["cmask_steps"]
                buf_actor[t] = act["actor"]
                buf_mode[t] = act["mode"]
                buf_target[t] = act["target"]
                buf_valid[t] = act["step_valid"]
                buf_active[t] = act["is_active"]
                buf_hastgt[t] = act["has_target"]
                buf_tmask[t] = act["tmask_steps"]
                buf_logp_a[t] = act["logp_actor"]
                buf_logp_m[t] = act["logp_mode"]
                buf_logp_t[t] = act["logp_target"]
                buf_val[t] = act["value"]

                step_res = vec.step(act["orders"], opps)
                for i, r in enumerate(step_res):
                    buf_rew[t, i] = r["reward"]
                    buf_done[t, i] = 1.0 if r["done"] else 0.0
                    if r["done"]:
                        info = r["info"]
                        info["vs_sp"] = use_sp[i]
                        ep_returns_window.append(info)
                        if use_sp[i]:
                            sc = 1.0 if info["reward"] > 0 else 0.5 if info["reward"] == 0 else 0.0
                            pool_wins[sp_idx] += sc
                            pool_games[sp_idx] += 1.0
                        for st in ep_step_indices[i]:
                            buf_aux_valid[st, i] = 1.0
                            buf_aux_margin[st, i] = float(np.clip(info["margin"] / 8.0, -2.0, 2.0))
                            buf_aux_collapse[st, i] = 1.0 if info["collapsed"] else 0.0
                        ep_step_indices[i].clear()
                        site, s_seed, side = next_env_cfg()
                        encs[i], opp_encs[i] = vec.reset_one(i, site, s_seed, side)
                    else:
                        encs[i] = r["enc"]
                        opp_encs[i] = r["enc_opp"]

            with torch.no_grad():
                last_spatial = torch.from_numpy(np.stack([e["spatial"] for e in encs])).to(device)
                last_glob = torch.from_numpy(np.stack([e["glob"] for e in encs])).to(device)
                last_cpos = torch.from_numpy(np.stack([e["corps_pos"] for e in encs])).to(device)
                last_cmask = torch.from_numpy(np.stack([e["corps_mask"] for e in encs])).to(device)
                last_val = model.forward_heads(last_spatial, last_glob, last_cpos, last_cmask)["value"].cpu().numpy()

            adv = np.zeros((T, n_envs), dtype=np.float32)
            last_gae = np.zeros(n_envs, dtype=np.float32)
            for t in reversed(range(T)):
                next_nonterm = 1.0 - buf_done[t]
                next_val = last_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * next_val * next_nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            N = T * n_envs
            b_spatial = torch.from_numpy(buf_spatial.reshape(N, N_SPATIAL_CHANNELS, 64, 64))
            b_glob = torch.from_numpy(buf_glob.reshape(N, N_GLOBAL_FEATURES))
            b_cpos = torch.from_numpy(buf_cpos.reshape(N, 16))
            b_cmask = torch.from_numpy(buf_cmask.reshape(N, 17))
            b_cmask_k = torch.from_numpy(buf_cmask_k.reshape(N, K, 17))
            b_actor = torch.from_numpy(buf_actor.reshape(N, K))
            b_mode = torch.from_numpy(buf_mode.reshape(N, K))
            b_target = torch.from_numpy(buf_target.reshape(N, K))
            b_valid = torch.from_numpy(buf_valid.reshape(N, K))
            b_active = torch.from_numpy(buf_active.reshape(N, K))
            b_hastgt = torch.from_numpy(buf_hastgt.reshape(N, K))
            b_tmask = torch.from_numpy(buf_tmask.reshape(N, K, N_CELLS))
            b_lpa = torch.from_numpy(buf_logp_a.reshape(N, K))
            b_lpm = torch.from_numpy(buf_logp_m.reshape(N, K))
            b_lpt = torch.from_numpy(buf_logp_t.reshape(N, K))
            b_adv = torch.from_numpy(adv.reshape(N))
            b_ret = torch.from_numpy(ret.reshape(N))
            b_auxv = torch.from_numpy(buf_aux_valid.reshape(N))
            b_auxm = torch.from_numpy(buf_aux_margin.reshape(N))
            b_auxc = torch.from_numpy(buf_aux_collapse.reshape(N))
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            model.train()
            pg_losses, vf_losses, aux_losses, ent_vals = [], [], [], []
            for _ in range(ppo_epochs):
                perm = torch.randperm(N)
                for start in range(0, N, minibatch_size):
                    mb = perm[start : start + minibatch_size]
                    out = model.forward_heads(
                        b_spatial[mb].to(device),
                        b_glob[mb].to(device),
                        b_cpos[mb].to(device),
                        b_cmask[mb].to(device),
                    )
                    adv_mb = b_adv[mb].to(device)
                    ret_mb = b_ret[mb].to(device)

                    def clip_pg(lp_new, lp_old, weight):
                        ratio = torch.exp((lp_new - lp_old).clamp(-10.0, 10.0))
                        s1 = ratio * adv_mb
                        s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                        return -(torch.minimum(s1, s2) * weight).sum() / weight.sum().clamp(min=1.0)

                    pg_total = torch.tensor(0.0, device=device)
                    ent_total = torch.tensor(0.0, device=device)
                    k_active_steps = 0.0
                    for k in range(K):
                        val_k = b_valid[mb, k].to(device).float()
                        if val_k.sum() < 1.0:
                            continue
                        k_active_steps += 1.0
                        cmk = b_cmask_k[mb, k].to(device)
                        act_k = b_actor[mb, k].to(device)
                        mode_k = b_mode[mb, k].to(device)
                        tgt_k = b_target[mb, k].to(device)
                        active_k = b_active[mb, k].to(device).float()
                        hastgt_k = b_hastgt[mb, k].to(device).float()

                        a_logits_k = out["actor_logits"].masked_fill(~cmk, -1e9)
                        dist_a = Categorical(logits=a_logits_k)
                        lpa_new = dist_a.log_prob(act_k)
                        ent_a = (dist_a.entropy() * val_k).sum() / val_k.sum().clamp(min=1.0)

                        mode_logits_k, target_logits_k = model.mode_and_target_logits(
                            out["ctx"], out["d64"], out["c_feats"], act_k
                        )
                        dist_m = Categorical(logits=mode_logits_k)
                        lpm_new = dist_m.log_prob(mode_k)
                        ent_m = (dist_m.entropy() * active_k).sum() / active_k.sum().clamp(min=1.0)

                        tmk = b_tmask[mb, k].to(device)
                        dist_t = Categorical(logits=target_logits_k.masked_fill(~tmk, -1e9))
                        lpt_new = dist_t.log_prob(tgt_k)
                        ent_t = (dist_t.entropy() * hastgt_k).sum() / hastgt_k.sum().clamp(min=1.0)

                        pg_k = (
                            clip_pg(lpa_new, b_lpa[mb, k].to(device), val_k)
                            + clip_pg(lpm_new, b_lpm[mb, k].to(device), active_k)
                            + clip_pg(lpt_new, b_lpt[mb, k].to(device), hastgt_k)
                        )
                        pg_total = pg_total + pg_k
                        ent_total = ent_total + (ent_a + ent_m + 0.25 * ent_t)

                    pg_loss = pg_total / max(k_active_steps, 1.0)
                    ent = ent_total / max(k_active_steps, 1.0)
                    vf_loss = F.mse_loss(out["value"], ret_mb)

                    auxv_mb = b_auxv[mb].to(device)
                    denom = auxv_mb.sum().clamp(min=1.0)
                    aux_m_loss = (F.smooth_l1_loss(out["aux_margin"], b_auxm[mb].to(device), reduction="none") * auxv_mb).sum() / denom
                    aux_c_loss = (F.binary_cross_entropy_with_logits(out["aux_collapse"], b_auxc[mb].to(device), reduction="none") * auxv_mb).sum() / denom
                    aux_loss = aux_m_loss + aux_c_loss

                    loss = pg_loss + vf_coef * vf_loss + aux_coef * aux_loss - ent_coef * ent
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    aux_losses.append(float(aux_loss.item()))
                    ent_vals.append(float(ent.item()))

            if upd % 12 == 0:
                snap = copy.deepcopy(model).eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                opponent_pool.append(snap)
                pool_wins.append(1.0)
                pool_games.append(2.0)
                if len(opponent_pool) > 8:
                    # Always preserve index 0 (initial anchor) and pop oldest middle snapshot
                    opponent_pool.pop(1)
                    pool_wins.pop(1)
                    pool_games.pop(1)

            recent = ep_returns_window[-48:]
            train_wr = float(np.mean([1.0 if r["reward"] > 0 else 0.5 if r["reward"] == 0 else 0.0 for r in recent])) if recent else 0.5
            row = dict(
                update=upd,
                steps=upd * N,
                episodes=len(ep_returns_window),
                sp_prob=round(sp_prob, 3),
                train_score_48=round(train_wr, 4),
                pg_loss=round(float(np.mean(pg_losses)), 4),
                vf_loss=round(float(np.mean(vf_losses)), 4),
                aux_loss=round(float(np.mean(aux_losses)), 4),
                entropy=round(float(np.mean(ent_vals)), 3),
                sec=round(time.monotonic() - t_u, 2),
            )
            if upd % 25 == 0 or upd == updates:
                ev = evaluate_vs_staff(model, device, seeds=eval_seed_list, n_envs=n_envs, max_orders=K)
                row["eval"] = ev
                print(
                    f"[grand_ppo] upd={upd}/{updates} eps={row['episodes']} sp={sp_prob:.2f} "
                    f"train48={train_wr:.3f} eval_vs_staff={ev['overall_score']:.4f} "
                    f"(W={ev['by_site']['waterloo']['score']:.3f} A={ev['by_site']['austerlitz']['score']:.3f} L={ev['by_site']['leipzig']['score']:.3f}) "
                    f"vf={row['vf_loss']:.3f} {row['sec']}s",
                    flush=True,
                )
            elif upd % 10 == 0:
                print(
                    f"[grand_ppo] upd={upd}/{updates} eps={row['episodes']} sp={sp_prob:.2f} "
                    f"train48={train_wr:.3f} pg={row['pg_loss']:.3f} vf={row['vf_loss']:.3f} "
                    f"aux={row['aux_loss']:.3f} ent={row['entropy']:.2f} {row['sec']}s",
                    flush=True,
                )
            history.append(row)

    ckpt_path = out_dir / "grand_ppo_v2.pt"
    torch.save(
        dict(model=model.state_dict(), config=dict(updates=updates, n_envs=n_envs, steps_per_update=steps_per_update, max_orders=K, seed=seed)),
        ckpt_path,
    )
    summary = dict(
        params=n_params,
        max_orders=K,
        total_steps=updates * n_envs * steps_per_update,
        total_episodes=len(ep_returns_window),
        init_eval=init_eval,
        final_eval=history[-1]["eval"],
        history=history,
    )
    (out_dir / "summary_v2.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[grand_ppo] DONE. Final eval vs staff: {summary['final_eval']['overall_score']:.4f}", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/grand_ppo_v2"))
    p.add_argument("--updates", type=int, default=160)
    p.add_argument("--n-envs", type=int, default=12)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--max-orders", type=int, default=4)
    p.add_argument("--eval-seeds", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train(
        args.out,
        updates=args.updates,
        n_envs=args.n_envs,
        steps_per_update=args.steps,
        max_orders=args.max_orders,
        eval_seeds=args.eval_seeds,
        seed=args.seed,
    )
