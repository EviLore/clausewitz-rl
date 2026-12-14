"""Batched PyTorch PPO + GAE + auxiliary outcome trainer for 64x64 Clausewitz II."""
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
from .obs import N_CELLS, N_GLOBAL_FEATURES, N_MODES, N_SPATIAL_CHANNELS, SITES, build_order
from .vec_env import VecGrandEnv

UNTARGETED_MODES = None  # Populated from obs["modes"]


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
):
    B = len(encs)
    spatial = torch.from_numpy(np.stack([e["spatial"] for e in encs])).to(device)
    glob = torch.from_numpy(np.stack([e["glob"] for e in encs])).to(device)
    corps_pos = torch.from_numpy(np.stack([e["corps_pos"] for e in encs])).to(device)
    corps_mask = torch.from_numpy(np.stack([e["corps_mask"] for e in encs])).to(device)

    out = model.forward_heads(spatial, glob, corps_pos, corps_mask)
    actor_dist = Categorical(logits=out["actor_logits"])
    actor = out["actor_logits"].argmax(dim=-1) if deterministic else actor_dist.sample()
    logp_actor = actor_dist.log_prob(actor)

    mode_logits, target_logits = model.mode_and_target_logits(
        out["ctx"], out["d64"], out["c_feats"], actor
    )
    mode_dist = Categorical(logits=mode_logits)
    mode = mode_logits.argmax(dim=-1) if deterministic else mode_dist.sample()
    logp_mode = mode_dist.log_prob(mode)

    # Mask reachable targets for each env's selected corps
    t_masks = np.zeros((B, N_CELLS), dtype=np.bool_)
    is_active = (actor > 0).cpu().numpy()
    actor_np = actor.cpu().numpy()
    mode_np = mode.cpu().numpy()
    has_target = np.zeros(B, dtype=np.bool_)

    for i in range(B):
        if is_active[i]:
            slot = int(actor_np[i]) - 1
            mode_name = slots[i].obs["modes"][int(mode_np[i])]
            if mode_name not in UNTARGETED:
                has_target[i] = True
                reg = int(encs[i]["corps_regions"][slot])
                t_masks[i] = _target_mask_for(slots[i].routes, reg)
            else:
                t_masks[i, 0] = True
        else:
            t_masks[i, 0] = True

    t_mask_t = torch.from_numpy(t_masks).to(device)
    masked_t_logits = target_logits.masked_fill(~t_mask_t, -1e9)
    target_dist = Categorical(logits=masked_t_logits)
    target = masked_t_logits.argmax(dim=-1) if deterministic else target_dist.sample()
    logp_target = target_dist.log_prob(target)

    has_target_t = torch.from_numpy(has_target).to(device)
    is_active_t = torch.from_numpy(is_active).to(device)
    # Normalized per-decision logp components (stored separately for clean PPO ratio)
    total_logp = (
        logp_actor
        + is_active_t.float() * logp_mode
        + has_target_t.float() * logp_target
    )

    orders_list = []
    target_np = target.cpu().numpy()
    for i in range(B):
        orders_list.append(
            build_order(slots[i].obs, encs[i]["corps"], int(actor_np[i]), int(mode_np[i]), int(target_np[i]))
        )

    return dict(
        orders=orders_list,
        actor=actor_np,
        mode=mode_np,
        target=target_np,
        is_active=is_active,
        has_target=has_target,
        target_mask=t_masks,
        logp_actor=logp_actor.cpu().numpy(),
        logp_mode=logp_mode.cpu().numpy(),
        logp_target=logp_target.cpu().numpy(),
        logp=total_logp.cpu().numpy(),
        value=out["value"].cpu().numpy(),
    )


def evaluate_vs_staff(
    model: GrandSpatialActorCritic,
    device: torch.device,
    sites: tuple[str, ...] = SITES,
    seeds: list[int] | None = None,
    n_envs: int = 12,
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
            act = act_batch(model, live_encs, live_slots, device, deterministic=False)
            orders = [[] for _ in range(vec.n_envs)]
            opps = ["staff" for _ in range(vec.n_envs)]
            for k, env_i in enumerate(live_ids):
                orders[env_i] = act["orders"][k]
            # Step only live envs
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
    updates: int = 80,
    n_envs: int = 12,
    steps_per_update: int = 128,
    ppo_epochs: int = 4,
    minibatch_size: int = 256,
    lr: float = 3e-4,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.015,
    vf_coef: float = 0.5,
    aux_coef: float = 0.2,
    self_play_frac: float = 0.25,
    seed: int = 42,
    eval_seeds: int = 8,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[grand_ppo] device={device} n_envs={n_envs} updates={updates}", flush=True)

    model = GrandSpatialActorCritic(width=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[grand_ppo] params={n_params:,}", flush=True)

    # Initial held-out eval before training
    t0 = time.monotonic()
    eval_seed_list = list(range(62001, 62001 + eval_seeds))
    init_eval = evaluate_vs_staff(model, device, seeds=eval_seed_list, n_envs=n_envs)
    print(f"[grand_ppo] init eval ({time.monotonic()-t0:.1f}s): overall={init_eval['overall_score']:.4f} {init_eval['by_site']}", flush=True)

    rng = np.random.default_rng(seed)
    train_seed_counter = 60000
    opponent_pool: list[GrandSpatialActorCritic] = []
    history = []

    def next_env_cfg():
        nonlocal train_seed_counter
        train_seed_counter += 1
        site = SITES[train_seed_counter % len(SITES)]
        side = train_seed_counter % 2
        return site, train_seed_counter, side

    with VecGrandEnv(n_envs) as vec:
        init_cfgs = [next_env_cfg() for _ in range(n_envs)]
        encs, opp_encs = vec.reset_all(
            [c[0] for c in init_cfgs],
            [c[1] for c in init_cfgs],
            [c[2] for c in init_cfgs],
        )
        # Track episode buffers for terminal auxiliary targets (margin, collapse)
        ep_start_step = [0] * n_envs
        ep_returns_window: list[dict] = []

        for upd in range(1, updates + 1):
            t_u = time.monotonic()
            model.eval()
            T = steps_per_update
            # Pick a frozen self-play opponent for a fraction of envs if pool non-empty
            use_sp = [bool(opponent_pool and rng.random() < self_play_frac) for _ in range(n_envs)]
            sp_opp = opponent_pool[int(rng.integers(0, len(opponent_pool)))] if opponent_pool else None

            buf_spatial = np.zeros((T, n_envs, N_SPATIAL_CHANNELS, 64, 64), dtype=np.float32)
            buf_glob = np.zeros((T, n_envs, N_GLOBAL_FEATURES), dtype=np.float32)
            buf_cpos = np.zeros((T, n_envs, 16), dtype=np.int64)
            buf_cmask = np.zeros((T, n_envs, 17), dtype=np.bool_)
            buf_actor = np.zeros((T, n_envs), dtype=np.int64)
            buf_mode = np.zeros((T, n_envs), dtype=np.int64)
            buf_target = np.zeros((T, n_envs), dtype=np.int64)
            buf_active = np.zeros((T, n_envs), dtype=np.bool_)
            buf_hastgt = np.zeros((T, n_envs), dtype=np.bool_)
            buf_tmask = np.zeros((T, n_envs, N_CELLS), dtype=np.bool_)
            buf_logp_a = np.zeros((T, n_envs), dtype=np.float32)
            buf_logp_m = np.zeros((T, n_envs), dtype=np.float32)
            buf_logp_t = np.zeros((T, n_envs), dtype=np.float32)
            buf_val = np.zeros((T, n_envs), dtype=np.float32)
            buf_rew = np.zeros((T, n_envs), dtype=np.float32)
            buf_done = np.zeros((T, n_envs), dtype=np.float32)
            buf_aux_valid = np.zeros((T, n_envs), dtype=np.float32)
            buf_aux_margin = np.zeros((T, n_envs), dtype=np.float32)
            buf_aux_collapse = np.zeros((T, n_envs), dtype=np.float32)

            ep_step_indices: list[list[int]] = [[] for _ in range(n_envs)]

            for t in range(T):
                act = act_batch(model, encs, vec.slots, device, deterministic=False)
                opps: list = ["staff"] * n_envs
                if sp_opp is not None:
                    sp_ids = [i for i in range(n_envs) if use_sp[i]]
                    if sp_ids:
                        # Build temporary view-compatible wrappers for opponent
                        opp_act = act_batch(
                            sp_opp,
                            [opp_encs[i] for i in sp_ids],
                            [type("S", (), dict(obs=vec.slots[i].opp_obs, routes=vec.slots[i].routes))() for i in sp_ids],
                            device,
                            deterministic=False,
                        )
                        for k, ei in enumerate(sp_ids):
                            opps[ei] = opp_act["orders"][k]

                for i in range(n_envs):
                    buf_spatial[t, i] = encs[i]["spatial"]
                    buf_glob[t, i] = encs[i]["glob"]
                    buf_cpos[t, i] = encs[i]["corps_pos"]
                    buf_cmask[t, i] = encs[i]["corps_mask"]
                    ep_step_indices[i].append(t)

                buf_actor[t] = act["actor"]
                buf_mode[t] = act["mode"]
                buf_target[t] = act["target"]
                buf_active[t] = act["is_active"]
                buf_hastgt[t] = act["has_target"]
                buf_tmask[t] = act["target_mask"]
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
                        ep_returns_window.append(info)
                        # Backfill KataGo-style auxiliary outcome targets for this episode's steps in buffer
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

            # Bootstrap last value
            with torch.no_grad():
                last_spatial = torch.from_numpy(np.stack([e["spatial"] for e in encs])).to(device)
                last_glob = torch.from_numpy(np.stack([e["glob"] for e in encs])).to(device)
                last_cpos = torch.from_numpy(np.stack([e["corps_pos"] for e in encs])).to(device)
                last_cmask = torch.from_numpy(np.stack([e["corps_mask"] for e in encs])).to(device)
                last_val = model.forward_heads(last_spatial, last_glob, last_cpos, last_cmask)["value"].cpu().numpy()

            # Compute GAE advantages & returns
            adv = np.zeros((T, n_envs), dtype=np.float32)
            last_gae = np.zeros(n_envs, dtype=np.float32)
            for t in reversed(range(T)):
                next_nonterm = 1.0 - buf_done[t]
                next_val = last_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * next_val * next_nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            # Flatten batch
            N = T * n_envs
            b_spatial = torch.from_numpy(buf_spatial.reshape(N, N_SPATIAL_CHANNELS, 64, 64))
            b_glob = torch.from_numpy(buf_glob.reshape(N, N_GLOBAL_FEATURES))
            b_cpos = torch.from_numpy(buf_cpos.reshape(N, 16))
            b_cmask = torch.from_numpy(buf_cmask.reshape(N, 17))
            b_actor = torch.from_numpy(buf_actor.reshape(N))
            b_mode = torch.from_numpy(buf_mode.reshape(N))
            b_target = torch.from_numpy(buf_target.reshape(N))
            b_active = torch.from_numpy(buf_active.reshape(N))
            b_hastgt = torch.from_numpy(buf_hastgt.reshape(N))
            b_tmask = torch.from_numpy(buf_tmask.reshape(N, N_CELLS))
            b_lpa = torch.from_numpy(buf_logp_a.reshape(N))
            b_lpm = torch.from_numpy(buf_logp_m.reshape(N))
            b_lpt = torch.from_numpy(buf_logp_t.reshape(N))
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
                    act_mb = b_actor[mb].to(device)
                    mode_mb = b_mode[mb].to(device)
                    tgt_mb = b_target[mb].to(device)
                    active_mb = b_active[mb].to(device).float()
                    hastgt_mb = b_hastgt[mb].to(device).float()
                    adv_mb = b_adv[mb].to(device)
                    ret_mb = b_ret[mb].to(device)

                    dist_a = Categorical(logits=out["actor_logits"])
                    lpa_new = dist_a.log_prob(act_mb)
                    ent_a = dist_a.entropy()

                    mode_logits, target_logits = model.mode_and_target_logits(
                        out["ctx"], out["d64"], out["c_feats"], act_mb
                    )
                    dist_m = Categorical(logits=mode_logits)
                    lpm_new = dist_m.log_prob(mode_mb)
                    ent_m = dist_m.entropy()

                    tmask_mb = b_tmask[mb].to(device)
                    dist_t = Categorical(logits=target_logits.masked_fill(~tmask_mb, -1e9))
                    lpt_new = dist_t.log_prob(tgt_mb)
                    ent_t = dist_t.entropy()

                    # Per-factor clipped PPO surrogate (prevents target head from swamping stop/actor)
                    def clip_pg(lp_new, lp_old, weight):
                        ratio = torch.exp((lp_new - lp_old).clamp(-10.0, 10.0))
                        s1 = ratio * adv_mb
                        s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                        return -(torch.minimum(s1, s2) * weight).sum() / weight.sum().clamp(min=1.0)

                    pg_a = clip_pg(lpa_new, b_lpa[mb].to(device), torch.ones_like(active_mb))
                    pg_m = clip_pg(lpm_new, b_lpm[mb].to(device), active_mb)
                    pg_t = clip_pg(lpt_new, b_lpt[mb].to(device), hastgt_mb)
                    pg_loss = pg_a + pg_m + pg_t

                    vf_loss = F.mse_loss(out["value"], ret_mb)

                    auxv_mb = b_auxv[mb].to(device)
                    denom = auxv_mb.sum().clamp(min=1.0)
                    aux_m_loss = (F.smooth_l1_loss(out["aux_margin"], b_auxm[mb].to(device), reduction="none") * auxv_mb).sum() / denom
                    aux_c_loss = (F.binary_cross_entropy_with_logits(out["aux_collapse"], b_auxc[mb].to(device), reduction="none") * auxv_mb).sum() / denom
                    aux_loss = aux_m_loss + aux_c_loss

                    # Normalized entropy across heads
                    ent = (
                        ent_a.mean()
                        + (ent_m * active_mb).sum() / active_mb.sum().clamp(min=1.0)
                        + 0.25 * (ent_t * hastgt_mb).sum() / hastgt_mb.sum().clamp(min=1.0)
                    )
                    loss = pg_loss + vf_coef * vf_loss + aux_coef * aux_loss - ent_coef * ent

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    aux_losses.append(float(aux_loss.item()))
                    ent_vals.append(float(ent.item()))

            if upd % 15 == 0:
                snap = copy.deepcopy(model).eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                opponent_pool.append(snap)
                if len(opponent_pool) > 6:
                    opponent_pool.pop(0)

            recent = ep_returns_window[-48:]
            train_wr = float(np.mean([1.0 if r["reward"] > 0 else 0.5 if r["reward"] == 0 else 0.0 for r in recent])) if recent else 0.5
            row = dict(
                update=upd,
                steps=upd * N,
                episodes=len(ep_returns_window),
                train_score_48=round(train_wr, 4),
                pg_loss=round(float(np.mean(pg_losses)), 4),
                vf_loss=round(float(np.mean(vf_losses)), 4),
                aux_loss=round(float(np.mean(aux_losses)), 4),
                entropy=round(float(np.mean(ent_vals)), 3),
                sec=round(time.monotonic() - t_u, 2),
            )
            if upd % 20 == 0 or upd == updates:
                ev = evaluate_vs_staff(model, device, seeds=eval_seed_list, n_envs=n_envs)
                row["eval"] = ev
                print(
                    f"[grand_ppo] upd={upd}/{updates} eps={row['episodes']} "
                    f"train48={train_wr:.3f} eval_vs_staff={ev['overall_score']:.4f} "
                    f"(W={ev['by_site']['waterloo']['score']:.3f} A={ev['by_site']['austerlitz']['score']:.3f} L={ev['by_site']['leipzig']['score']:.3f}) "
                    f"vf={row['vf_loss']:.3f} {row['sec']}s",
                    flush=True,
                )
            elif upd % 5 == 0:
                print(
                    f"[grand_ppo] upd={upd}/{updates} eps={row['episodes']} "
                    f"train48={train_wr:.3f} pg={row['pg_loss']:.3f} vf={row['vf_loss']:.3f} "
                    f"aux={row['aux_loss']:.3f} ent={row['entropy']:.2f} {row['sec']}s",
                    flush=True,
                )
            history.append(row)

    ckpt_path = out_dir / "grand_ppo.pt"
    torch.save(dict(model=model.state_dict(), config=dict(updates=updates, n_envs=n_envs, steps_per_update=steps_per_update, seed=seed)), ckpt_path)
    summary = dict(
        params=n_params,
        total_steps=updates * n_envs * steps_per_update,
        total_episodes=len(ep_returns_window),
        init_eval=init_eval,
        final_eval=history[-1]["eval"],
        history=history,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[grand_ppo] DONE. Final eval vs staff: {summary['final_eval']['overall_score']:.4f}", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/grand_ppo"))
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--n-envs", type=int, default=12)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--eval-seeds", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train(args.out, updates=args.updates, n_envs=args.n_envs, steps_per_update=args.steps, eval_seeds=args.eval_seeds, seed=args.seed)
