"""Batched PyTorch PPO + GAE + auxiliary outcome trainer for 64x64 Clausewitz II.

v2.1 audit-hardened upgrades:
  - Multi-order turn capacity (up to `max_orders=4` corps orders per turn while
    running the 64x64 UNet spatial trunk only ONCE per turn).
  - Strictly disjoint train / dev-validation / locked-test seed pools enforced
    at runtime & in CI (zero train/eval overlap).
  - Per-episode pinned PFSP opponents (opponent type & snapshot ID persist for
    an entire campaign, active snapshots cannot be evicted, and PFSP credits
    strictly the pinned episode opponent).
  - Isolated per-game / per-seat action sampling RNGs (eval frequency and job
    order never alter training RNG or evaluated trajectories).
  - Exact engine weather encoding, seat-specific collapse targets (`!standing`),
    cosine LR decay, best-validation checkpoint tracking, and per-game logs.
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
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from research.independent.orders import UNTARGETED
from research.independent_v2.scenarios import (
    DEV_EVAL_SEEDS,
    GRAND_PPO_TRAIN_START,
    LOCKED_TEST_SEEDS,
    assert_disjoint_panels,
    engine_sha256,
)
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


def _row_seed(policy_seed: int, game_seed: int, turn: int, side: int, step_k: int, factor: int) -> int:
    h = hashlib.blake2b(
        f"{policy_seed}:{game_seed}:{turn}:{side}:{step_k}:{factor}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


def _sample_isolated(
    logits: torch.Tensor,
    *,
    deterministic: bool,
    policy_seed: int,
    slots,
    step_k: int,
    factor: int,
    rollout_gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample categorical actions without touching global PyTorch RNG state."""
    if deterministic:
        return logits.argmax(dim=-1)
    probs_cpu = torch.softmax(logits.detach().float(), dim=-1).cpu()
    if rollout_gen is not None:
        return torch.multinomial(probs_cpu, num_samples=1, generator=rollout_gen).squeeze(-1).to(logits.device)
    picks = []
    for i, sl in enumerate(slots):
        g_seed = int(getattr(sl, "seed", 0))
        turn = int(sl.obs["turn"])
        side = int(sl.obs["side"])
        gen = torch.Generator()
        gen.manual_seed(_row_seed(policy_seed, g_seed, turn, side, step_k, factor))
        picks.append(int(torch.multinomial(probs_cpu[i], num_samples=1, generator=gen).item()))
    return torch.tensor(picks, dtype=torch.long, device=logits.device)


@torch.no_grad()
def act_batch(
    model: GrandSpatialActorCritic,
    encs: list[dict],
    slots,
    device: torch.device,
    deterministic: bool = False,
    max_orders: int = 4,
    *,
    policy_seed: int = 101,
    rollout_gen: torch.Generator | None = None,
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
    raw_ctx = out["ctx"]
    raw_d64 = out["d64"]
    raw_cfeats = out["c_feats"]
    base_actor_logits = out["actor_logits"]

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
        actor_k = _sample_isolated(
            a_logits_k, deterministic=deterministic, policy_seed=policy_seed,
            slots=slots, step_k=k, factor=0, rollout_gen=rollout_gen,
        )
        lpa_k = actor_dist.log_prob(actor_k)

        mode_logits_k, target_logits_k = model.mode_and_target_logits(
            raw_ctx, raw_d64, raw_cfeats, actor_k
        )
        mode_dist = Categorical(logits=mode_logits_k)
        mode_k = _sample_isolated(
            mode_logits_k, deterministic=deterministic, policy_seed=policy_seed,
            slots=slots, step_k=k, factor=1, rollout_gen=rollout_gen,
        )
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
                cur_cmask[i, int(actor_np[i])] = False
            else:
                t_masks[i, 0] = True
                still_going[i] = False

        t_mask_t = torch.from_numpy(t_masks).to(device)
        masked_t_logits = target_logits_k.masked_fill(~t_mask_t, -1e9)
        target_dist = Categorical(logits=masked_t_logits)
        target_k = _sample_isolated(
            masked_t_logits, deterministic=deterministic, policy_seed=policy_seed,
            slots=slots, step_k=k, factor=2, rollout_gen=rollout_gen,
        )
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
    *,
    policy_seed: int = 101,
    deterministic: bool = False,
    legacy_weather: bool = False,
) -> dict:
    """Seat-swapped evaluation vs built-in staff with isolated per-game/per-seat RNG streams."""
    model.eval()
    seeds = list(seeds) if seeds is not None else list(DEV_EVAL_SEEDS[:8])
    jobs = [(site, int(seed), side) for site in sites for seed in seeds for side in (0, 1)]
    results = []

    with VecGrandEnv(min(n_envs, len(jobs)), legacy_weather=legacy_weather) as vec:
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
            act = act_batch(
                model, live_encs, live_slots, device,
                deterministic=deterministic, max_orders=max_orders,
                policy_seed=policy_seed, rollout_gen=None,
            )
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

    results_sorted = sorted(results, key=lambda r: (SITES.index(r["site"]) if r["site"] in SITES else 99, r["seed"], r["side"]))
    summary: dict = {
        "total_games": len(results_sorted),
        "seeds": seeds,
        "policy_seed": int(policy_seed),
        "deterministic": bool(deterministic),
        "legacy_weather": bool(legacy_weather),
        "engine_sha256": engine_sha256(),
        "by_site": {},
        "per_game_records": results_sorted,
    }
    for site in sites:
        sub = [r for r in results_sorted if r["site"] == site]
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
                own_army_broken_rate=round(float(np.mean([r["own_army_broken"] for r in ss])), 4),
            )
        all_score = np.mean([1.0 if r["reward"] > 0 else 0.5 if r["reward"] == 0 else 0.0 for r in sub])
        summary["by_site"][site] = dict(
            score=round(float(all_score), 4),
            mean_margin=round(float(np.mean([r["margin"] for r in sub])), 3),
            **by_side,
        )
    overall = np.mean([1.0 if r["reward"] > 0 else 0.5 if r["reward"] == 0 else 0.0 for r in results_sorted])
    summary["overall_score"] = round(float(overall), 4)
    summary["overall_margin"] = round(float(np.mean([r["margin"] for r in results_sorted])), 3)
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
    pbrs_coef: float = 0.25,
    self_play_start: float = 0.65,
    self_play_end: float = 0.45,
    max_orders: int = 4,
    seed: int = 42,
    eval_seeds: int = 8,
    eval_every: int = 25,
    train_seed_start: int = GRAND_PPO_TRAIN_START,
    val_seed_list: list[int] | None = None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = max(1, int(max_orders))
    eval_seed_list = list(val_seed_list) if val_seed_list is not None else list(DEV_EVAL_SEEDS[:eval_seeds])

    # Strictly enforce disjoint train / validation / locked-test seed pools!
    max_est_episodes = updates * n_envs * max(2, steps_per_update // 20) + n_envs + 50
    assert_disjoint_panels(
        grand_train=range(train_seed_start, train_seed_start + max_est_episodes),
        grand_val=eval_seed_list,
        grand_locked_test=LOCKED_TEST_SEEDS,
    )

    print(
        f"[grand_ppo] device={device} n_envs={n_envs} updates={updates} max_orders={K} "
        f"train_seeds={train_seed_start}+ val_seeds={eval_seed_list}",
        flush=True,
    )

    model = GrandSpatialActorCritic(width=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(updates, 1), eta_min=lr * 0.1)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[grand_ppo] params={n_params:,}", flush=True)

    # Isolated local RNGs for training action sampling and minibatch shuffling (independent of eval!)
    train_act_gen = torch.Generator()
    train_act_gen.manual_seed(seed * 1009 + 17)
    train_opp_gen = torch.Generator()
    train_opp_gen.manual_seed(seed * 1009 + 31)
    train_perm_gen = torch.Generator()
    train_perm_gen.manual_seed(seed * 1009 + 53)

    t0 = time.monotonic()
    init_eval = evaluate_vs_staff(
        model, device, seeds=eval_seed_list, n_envs=n_envs, max_orders=K, policy_seed=101
    )
    print(
        f"[grand_ppo] init val eval ({time.monotonic()-t0:.1f}s): overall={init_eval['overall_score']:.4f} "
        f"(W={init_eval['by_site']['waterloo']['score']:.3f} A={init_eval['by_site']['austerlitz']['score']:.3f} L={init_eval['by_site']['leipzig']['score']:.3f})",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    train_seed_counter = int(train_seed_start) - 1
    init_snap = copy.deepcopy(model).eval()
    for p in init_snap.parameters():
        p.requires_grad_(False)

    # Keyed PFSP snapshot pool so active snapshots pinned by ongoing episodes are NEVER evicted!
    next_snap_id = 1
    opponent_pool: dict[int, GrandSpatialActorCritic] = {0: init_snap}
    pool_wins: dict[int, float] = {0: 1.0}
    pool_games: dict[int, float] = {0: 2.0}
    history = []
    best_val_score = -1.0
    best_val_update = 0
    seen_train_seeds: set[int] = set()

    def next_env_cfg():
        nonlocal train_seed_counter
        train_seed_counter += 1
        seen_train_seeds.add(train_seed_counter)
        site = SITES[train_seed_counter % len(SITES)]
        side = train_seed_counter % 2
        return site, train_seed_counter, side

    def pick_pfsp_id() -> int:
        ids = sorted(opponent_pool.keys())
        wrs = np.array([pool_wins[sid] / max(pool_games[sid], 1.0) for sid in ids], dtype=np.float64)
        weights = (1.0 - wrs + 0.15) ** 2
        probs = weights / weights.sum()
        return int(ids[int(rng.choice(len(ids), p=probs))])

    def assign_episode_opponent(sp_prob: float) -> int | None:
        return pick_pfsp_id() if rng.random() < sp_prob else None

    with VecGrandEnv(n_envs) as vec:
        init_cfgs = [next_env_cfg() for _ in range(n_envs)]
        encs, opp_encs = vec.reset_all(
            [c[0] for c in init_cfgs],
            [c[1] for c in init_cfgs],
            [c[2] for c in init_cfgs],
        )
        # Pin opponent per environment for the entire duration of each episode!
        env_opp_id: list[int | None] = [assign_episode_opponent(self_play_start) for _ in range(n_envs)]
        ep_returns_window: list[dict] = []

        for upd in range(1, updates + 1):
            t_u = time.monotonic()
            model.eval()
            T = steps_per_update
            frac = (upd - 1) / max(updates - 1, 1)
            sp_prob = self_play_start + frac * (self_play_end - self_play_start)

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
            buf_side = np.zeros((T, n_envs), dtype=np.int64)
            buf_aux_valid = np.zeros((T, n_envs), dtype=np.float32)
            buf_aux_margin = np.zeros((T, n_envs), dtype=np.float32)
            buf_aux_collapse = np.zeros((T, n_envs), dtype=np.float32)

            ep_step_indices: list[list[int]] = [[] for _ in range(n_envs)]

            for t in range(T):
                act = act_batch(
                    model, encs, vec.slots, device,
                    deterministic=False, max_orders=K, rollout_gen=train_act_gen,
                )
                opps: list = ["staff"] * n_envs
                # Group active self-play environments by their pinned snapshot ID
                by_snap: dict[int, list[int]] = {}
                for i, oid in enumerate(env_opp_id):
                    if oid is not None:
                        by_snap.setdefault(oid, []).append(i)
                for oid, sp_ids in by_snap.items():
                    opp_act = act_batch(
                        opponent_pool[oid],
                        [opp_encs[i] for i in sp_ids],
                        [
                            type("S", (), dict(obs=vec.slots[i].opp_obs, routes=vec.slots[i].routes, seed=vec.slots[i].seed))()
                            for i in sp_ids
                        ],
                        device,
                        deterministic=False,
                        max_orders=K,
                        rollout_gen=train_opp_gen,
                    )
                    for k_i, ei in enumerate(sp_ids):
                        opps[ei] = opp_act["orders"][k_i]

                for i in range(n_envs):
                    buf_spatial[t, i] = encs[i]["spatial"]
                    buf_glob[t, i] = encs[i]["glob"]
                    buf_cpos[t, i] = encs[i]["corps_pos"]
                    buf_cmask[t, i] = encs[i]["corps_mask"]
                    buf_side[t, i] = vec.slots[i].side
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
                    phi_prev = float(encs[i]["public_potential"])
                    phi_next = 0.0 if r["done"] else float(r["enc"]["public_potential"])
                    shaped_r = float(r["reward"]) + float(pbrs_coef) * (gamma * phi_next - phi_prev)
                    buf_rew[t, i] = shaped_r
                    buf_done[t, i] = 1.0 if r["done"] else 0.0
                    if r["done"]:
                        info = r["info"]
                        pinned_oid = env_opp_id[i]
                        info["vs_sp"] = pinned_oid is not None
                        info["opponent_id"] = pinned_oid
                        ep_returns_window.append(info)
                        if pinned_oid is not None:
                            sc = 1.0 if info["reward"] > 0 else 0.5 if info["reward"] == 0 else 0.0
                            pool_wins[pinned_oid] += sc
                            pool_games[pinned_oid] += 1.0
                        for st in ep_step_indices[i]:
                            buf_aux_valid[st, i] = 1.0
                            buf_aux_margin[st, i] = float(np.clip(info["margin"] / 8.0, -2.0, 2.0))
                            buf_aux_collapse[st, i] = 1.0 if info["collapsed"] else 0.0
                        ep_step_indices[i].clear()
                        site, s_seed, side = next_env_cfg()
                        encs[i], opp_encs[i] = vec.reset_one(i, site, s_seed, side)
                        # Assign fresh opponent strictly on episode reset!
                        env_opp_id[i] = assign_episode_opponent(sp_prob)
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
            b_side = torch.from_numpy(buf_side.reshape(N))
            b_auxv = torch.from_numpy(buf_aux_valid.reshape(N))
            b_auxm = torch.from_numpy(buf_aux_margin.reshape(N))
            b_auxc = torch.from_numpy(buf_aux_collapse.reshape(N))
            # Per-seat advantage standardization prevents lopsided-seat reward bias (e.g., Waterloo France vs Coalition)
            b_adv_norm = torch.zeros_like(b_adv)
            for seat_val in (0, 1):
                sm = b_side == seat_val
                if int(sm.sum().item()) >= 2:
                    sub = b_adv[sm]
                    b_adv_norm[sm] = (sub - sub.mean()) / (sub.std() + 1e-8)
                elif int(sm.sum().item()) == 1:
                    b_adv_norm[sm] = 0.0
            b_adv = b_adv_norm

            model.train()
            pg_losses, vf_losses, aux_losses, ent_vals = [], [], [], []
            for _ in range(ppo_epochs):
                perm = torch.randperm(N, generator=train_perm_gen)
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

            scheduler.step()

            if upd % 12 == 0:
                snap = copy.deepcopy(model).eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                opponent_pool[next_snap_id] = snap
                pool_wins[next_snap_id] = 1.0
                pool_games[next_snap_id] = 2.0
                next_snap_id += 1
                # Prune oldest non-anchor snapshot that is NOT currently pinned by any active episode!
                active_oids = {oid for oid in env_opp_id if oid is not None}
                while len(opponent_pool) > 8:
                    evictable = [sid for sid in sorted(opponent_pool.keys()) if sid != 0 and sid not in active_oids]
                    if not evictable:
                        break
                    victim = evictable[0]
                    del opponent_pool[victim], pool_wins[victim], pool_games[victim]

            recent = ep_returns_window[-48:]
            train_wr = float(np.mean([1.0 if r["reward"] > 0 else 0.5 if r["reward"] == 0 else 0.0 for r in recent])) if recent else 0.5
            row = dict(
                update=upd,
                steps=upd * N,
                episodes=len(ep_returns_window),
                lr=round(float(optimizer.param_groups[0]["lr"]), 6),
                sp_prob=round(sp_prob, 3),
                train_score_48=round(train_wr, 4),
                pg_loss=round(float(np.mean(pg_losses)), 4),
                vf_loss=round(float(np.mean(vf_losses)), 4),
                aux_loss=round(float(np.mean(aux_losses)), 4),
                entropy=round(float(np.mean(ent_vals)), 3),
                sec=round(time.monotonic() - t_u, 2),
            )
            if (eval_every > 0 and upd % eval_every == 0) or upd == updates:
                ev = evaluate_vs_staff(
                    model, device, seeds=eval_seed_list, n_envs=n_envs, max_orders=K, policy_seed=101
                )
                row["eval"] = ev
                if ev["overall_score"] >= best_val_score:
                    best_val_score = ev["overall_score"]
                    best_val_update = upd
                    torch.save(
                        dict(
                            model=model.state_dict(),
                            config=dict(updates=upd, max_orders=K, pbrs_coef=float(pbrs_coef), seed=seed, weather_vocab="engine_v2"),
                        ),
                        out_dir / "best_val.pt",
                    )
                print(
                    f"[grand_ppo] upd={upd}/{updates} eps={row['episodes']} sp={sp_prob:.2f} lr={row['lr']:.5f} "
                    f"train48={train_wr:.3f} val_vs_staff={ev['overall_score']:.4f} "
                    f"(W={ev['by_site']['waterloo']['score']:.3f} A={ev['by_site']['austerlitz']['score']:.3f} L={ev['by_site']['leipzig']['score']:.3f}) "
                    f"vf={row['vf_loss']:.3f} {row['sec']}s",
                    flush=True,
                )
            elif upd % 10 == 0:
                print(
                    f"[grand_ppo] upd={upd}/{updates} eps={row['episodes']} sp={sp_prob:.2f} lr={row['lr']:.5f} "
                    f"train48={train_wr:.3f} pg={row['pg_loss']:.3f} vf={row['vf_loss']:.3f} "
                    f"aux={row['aux_loss']:.3f} ent={row['entropy']:.2f} {row['sec']}s",
                    flush=True,
                )
            history.append(row)

    # Final assertion verifying zero overlap between actual realized training seeds and eval/test panels
    assert_disjoint_panels(
        realized_train=seen_train_seeds,
        grand_val=eval_seed_list,
        grand_locked_test=LOCKED_TEST_SEEDS,
    )

    ckpt_path = out_dir / "grand_ppo_v2.pt"
    torch.save(
        dict(
            model=model.state_dict(),
            config=dict(
                updates=updates, n_envs=n_envs, steps_per_update=steps_per_update,
                max_orders=K, pbrs_coef=float(pbrs_coef), seed=seed, weather_vocab="engine_v2",
            ),
        ),
        ckpt_path,
    )
    summary = dict(
        params=n_params,
        max_orders=K,
        pbrs_coef=float(pbrs_coef),
        weather_vocab="engine_v2",
        engine_sha256=engine_sha256(),
        train_seed_range=[int(min(seen_train_seeds)), int(max(seen_train_seeds))],
        val_seeds=eval_seed_list,
        total_steps=updates * n_envs * steps_per_update,
        total_episodes=len(ep_returns_window),
        best_val_update=best_val_update,
        best_val_score=best_val_score,
        init_eval=init_eval,
        final_eval=history[-1]["eval"],
        history=history,
        weights_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
    )
    (out_dir / "summary_v2.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[grand_ppo] DONE. Final val eval vs staff: {summary['final_eval']['overall_score']:.4f}", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/grand_ppo_v2"))
    p.add_argument("--updates", type=int, default=160)
    p.add_argument("--n-envs", type=int, default=12)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--max-orders", type=int, default=4)
    p.add_argument("--pbrs-coef", type=float, default=0.25)
    p.add_argument("--eval-seeds", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train(
        args.out,
        updates=args.updates,
        n_envs=args.n_envs,
        steps_per_update=args.steps,
        max_orders=args.max_orders,
        pbrs_coef=args.pbrs_coef,
        eval_seeds=args.eval_seeds,
        eval_every=args.eval_every,
        seed=args.seed,
    )
