"""Two-Stage Champion RL Commander: Multi-Doctrine Distillation -> KL-Safe League PPO.

Follows the AlphaGo / AlphaStar two-stage training recipe across all 4 Clausewitzian
campaigns and all 10 historical battle-site geometries:

  Stage 1 (Tactical Policy Distillation):
    Collects expert demonstrations from a low-noise ``TacticalBot`` across all 4 theaters
    and all 10 battle sites, training ``HexPolicyNet`` (FiLM doctrine-conditioned) via
    masked cross-entropy + outcome-value regression to absorb combined-arms fundamentals.

  Stage 2 (RL Post-Training Beyond the Teacher):
    Fine-tunes the distilled policy with trust-region PPO (``target_kl=0.015``, Cosine LR,
    entropy annealing, soft teacher KL anchor, and WR-gated Self-Play League) so the
    neural policy discovers multi-turn strategies that surpass ``TacticalBot`` (> 1000 Elo).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clausewitz.cl.methods import CLMethodConfig, PolicyKLAnchor
from clausewitz.doctrine import DOCTRINE_DIM, THEATER_ORDER
from clausewitz.game import N_ACTIONS, WargameEnv
from clausewitz.hexgrid import COLS, ROWS
from clausewitz.obs import GLOBAL_DIM, OBS_CHANNELS, OBS_VERSION, encode_observation, to_canonical_action
from clausewitz.opponents import TacticalBot
from clausewitz.rl.models import HexPolicyNet
from clausewitz.rl.ppo import (
    FrozenPolicyOpponent,
    PPOConfig,
    collect_rollout,
    evaluate_on_theater,
    ppo_update,
)
from clausewitz.train import get_device


def collect_distillation_dataset(
    n_samples: int,
    seed: int = 42,
    board_shape: str = "random",
    gamma: float = 0.99,
) -> dict[str, np.ndarray]:
    """Collect multi-theater, multi-site tactical demonstrations from sharp TacticalBot."""
    rng = np.random.default_rng(seed)
    grids = np.empty((n_samples, OBS_CHANNELS, ROWS, COLS), dtype=np.float32)
    globals_v = np.empty((n_samples, GLOBAL_DIM), dtype=np.float32)
    doctrines = np.empty((n_samples, DOCTRINE_DIM), dtype=np.float32)
    masks = np.empty((n_samples, N_ACTIONS), dtype=bool)
    actions = np.empty((n_samples,), dtype=np.int64)
    returns = np.empty((n_samples,), dtype=np.float32)
    weights = np.empty((n_samples,), dtype=np.float32)

    count = 0
    episodes = 0
    while count < n_samples:
        theater = THEATER_ORDER[episodes % len(THEATER_ORDER)]
        env = WargameEnv(doctrine=theater, seed=int(rng.integers(1 << 30)), board_shape=board_shape)
        # Sharp teacher plays against slightly varied tactical opponent
        bots = [
            TacticalBot(aggression=float(rng.uniform(0.98, 1.08)), noise=0.02, seed=int(rng.integers(1 << 30))),
            TacticalBot(aggression=float(rng.uniform(0.95, 1.12)), noise=0.06, seed=int(rng.integers(1 << 30))),
        ]
        ep_buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        steps = 0
        while not env.done and steps < 900:
            p = env.current_player
            obs = encode_observation(env, player=p)
            act_world = bots[p].act(env)
            act_c = to_canonical_action(act_world, p)
            if p == 0 or env.turn % 2 == 0:
                ep_buf.append((p, obs.grid, obs.globals, obs.doctrine, obs.action_mask, act_c))
            env.step(act_world)
            steps += 1

        out0 = env.outcome(0)
        out1 = env.outcome(1)
        # Discount terminal outcome back over each player's trajectory
        n_ep = len(ep_buf)
        for idx, (p, g, gv, d, m, a_c) in enumerate(ep_buf):
            if count >= n_samples:
                break
            out_p = out0 if p == 0 else out1
            rem = n_ep - 1 - idx
            ret = float(out_p * (gamma ** (rem * 0.5)))
            # Emphasize winning trajectories slightly while keeping full coverage
            w = 1.25 if out_p > 0 else (1.0 if out_p == 0 else 0.75)
            grids[count] = g
            globals_v[count] = gv
            doctrines[count] = d
            masks[count] = m
            actions[count] = a_c
            returns[count] = ret
            weights[count] = w
            count += 1
        episodes += 1

    return {
        "grids": grids,
        "globals_v": globals_v,
        "doctrines": doctrines,
        "masks": masks,
        "actions": actions,
        "returns": returns,
        "weights": weights,
        "episodes": episodes,
    }


def distill_policy(
    model: HexPolicyNet,
    dataset: dict[str, np.ndarray],
    device: torch.device,
    epochs: int = 14,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> list[dict[str, float]]:
    """Train HexPolicyNet via masked cross-entropy + value regression on demonstrations."""
    model.train()
    n = dataset["actions"].shape[0]
    g_all = torch.from_numpy(dataset["grids"])
    gv_all = torch.from_numpy(dataset["globals_v"])
    d_all = torch.from_numpy(dataset["doctrines"])
    m_all = torch.from_numpy(dataset["masks"])
    a_all = torch.from_numpy(dataset["actions"])
    r_all = torch.from_numpy(dataset["returns"])
    w_all = torch.from_numpy(dataset["weights"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    logs: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        ce_sum = 0.0
        vf_sum = 0.0
        acc_sum = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            g = g_all[idx].to(device)
            gv = gv_all[idx].to(device)
            d = d_all[idx].to(device)
            m = m_all[idx].to(device)
            a = a_all[idx].to(device)
            r = r_all[idx].to(device)
            w = w_all[idx].to(device)

            logits, vals, _ = model(g, gv, m, d)
            log_probs = F.log_softmax(logits, dim=-1)
            # Mild label smoothing across legal actions only for well-calibrated RL init
            nll = -log_probs.gather(1, a.unsqueeze(-1)).squeeze(-1)
            legal_f = m.float()
            uniform_loss = -(log_probs * legal_f).sum(dim=-1) / legal_f.sum(dim=-1).clamp(min=1.0)
            ce_vec = 0.97 * nll + 0.03 * uniform_loss
            ce_loss = (ce_vec * w).mean()
            vf_loss = F.mse_loss(vals, r)
            loss = ce_loss + 0.5 * vf_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                acc = (logits.argmax(dim=-1) == a).float().mean().item()
            ce_sum += float(ce_loss.item())
            vf_sum += float(vf_loss.item())
            acc_sum += float(acc)
            batches += 1

        scheduler.step()
        rec = {
            "epoch": ep,
            "ce_loss": round(ce_sum / max(batches, 1), 4),
            "vf_loss": round(vf_sum / max(batches, 1), 4),
            "top1_acc": round(acc_sum / max(batches, 1), 4),
        }
        logs.append(rec)
        if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
            print(f"  [Distill] ep {ep:2d}/{epochs} | ce={rec['ce_loss']:.4f} vf={rec['vf_loss']:.4f} acc={rec['top1_acc']:.3f}")
    return logs


def evaluate_all_theaters(
    model: HexPolicyNet,
    device: torch.device,
    n_games: int = 40,
    seed: int = 1000,
    board_shape: str = "random",
) -> tuple[dict[str, float], float]:
    per_th: dict[str, float] = {}
    for j, th in enumerate(THEATER_ORDER):
        ev = evaluate_on_theater(
            model,
            th,
            n_games=n_games,
            device=device,
            seed=seed + j * 97,
            opponent_kind="tactical",
            board_shape=board_shape,
        )
        per_th[th] = round(float(ev["win_rate"]), 4)
    mean_wr = round(float(np.mean(list(per_th.values()))), 4)
    return per_th, mean_wr


def train_champion(
    d_model: int = 128,
    n_transformer_layers: int = 3,
    distill_samples: int = 32000,
    distill_epochs: int = 14,
    rl_updates: int = 80,
    rollout_steps: int = 2048,
    num_envs: int = 32,
    minibatch_size: int = 256,
    rl_lr: float = 1.0e-4,
    target_kl: float = 0.015,
    ent_coef_start: float = 0.005,
    ent_coef_end: float = 0.0012,
    shaping_coef: float = 0.35,
    kl_anchor_coef: float = 0.015,
    league_self_play_prob: float = 0.25,
    league_gate_wr: float = 0.55,
    eval_games: int = 40,
    seed: int = 42,
    device_str: str = "auto",
    output_dir: Path = Path("results"),
) -> dict:
    """Train two-stage Champion PPO (Distill -> KL-Safe League RL) and save best checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device(device_str)
    t0 = time.time()

    print(
        f"\n=== clausewitz-rl | CHAMPION PPO (Distill -> KL-Safe League RL) "
        f"| d={d_model}x{n_transformer_layers} | device={device} | seed={seed} ==="
    )
    model = HexPolicyNet(
        d_model=d_model,
        n_transformer_layers=n_transformer_layers,
        n_heads=4,
        condition_on_doctrine=True,
    ).to(device)

    # --- STAGE 1: Multi-Theater, 10-Site Policy Distillation ---
    print(f"\n[Stage 1] Collecting {distill_samples} multi-theater / 10-site expert decisions...")
    ds = collect_distillation_dataset(n_samples=distill_samples, seed=seed, board_shape="random")
    print(f"  Collected {distill_samples} decisions across {ds['episodes']} episodes in {time.time() - t0:.1f}s")
    distill_log = distill_policy(
        model, ds, device=device, epochs=distill_epochs, batch_size=minibatch_size, lr=1e-3
    )

    stage1_wr, stage1_mean = evaluate_all_theaters(
        model, device=device, n_games=eval_games, seed=seed + 5000, board_shape="random"
    )
    print(f"  [Stage 1 Eval vs TacticalBot] {stage1_wr} | Mean WR = {stage1_mean:.3f} ({time.time() - t0:.1f}s)")

    # Record soft KL anchor from Stage-1 distilled policy to prevent tactical forgetting
    kl_anchor = PolicyKLAnchor(max_per_theater=1024)
    anchor_idx = rng.choice(distill_samples, size=min(1024, distill_samples), replace=False)
    kl_anchor.record_theater(
        model,
        torch.from_numpy(ds["grids"][anchor_idx]).to(device),
        torch.from_numpy(ds["globals_v"][anchor_idx]).to(device),
        torch.from_numpy(ds["masks"][anchor_idx]).to(device),
        torch.from_numpy(ds["doctrines"][anchor_idx]).to(device),
    )

    best_mean_wr = stage1_mean
    best_per_theater = dict(stage1_wr)
    best_state = copy.deepcopy(model.state_dict())

    # --- STAGE 2: KL-Safe RL Post-Training Beyond the Teacher ---
    print(f"\n[Stage 2] KL-Safe League PPO ({rl_updates} updates x {rollout_steps} steps, target_kl={target_kl})")
    ppo_cfg = PPOConfig(
        rollout_steps=rollout_steps,
        num_envs=num_envs,
        minibatch_size=minibatch_size,
        lr=rl_lr,
        shaping_coef=shaping_coef,
        ent_coef=ent_coef_start,
        target_kl=target_kl,
    )
    cl_cfg = CLMethodConfig(
        name="champion_ppo",
        condition_on_doctrine=True,
        replay_prob=0.0,
        kl_anchor_coef=kl_anchor_coef,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=rl_lr, eps=1e-5)
    league_pool: list[object] = [FrozenPolicyOpponent(model, device=device, deterministic=False)]
    rl_history: list[dict] = []
    eval_history: list[dict] = [{"update": 0, "mean_wr": stage1_mean, "per_theater": stage1_wr}]

    for u in range(1, rl_updates + 1):
        frac = (u - 1) / max(1, rl_updates - 1)
        cur_lr = rl_lr * 0.12 + 0.5 * (rl_lr * 0.88) * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        ppo_cfg.ent_coef = float(ent_coef_start + (ent_coef_end - ent_coef_start) * frac)

        batch = collect_rollout(
            model=model,
            theater="all",
            prior_theaters=[],
            replay_prob=0.0,
            rollout_steps=ppo_cfg.rollout_steps,
            gamma=ppo_cfg.gamma,
            gae_lambda=ppo_cfg.gae_lambda,
            shaping_coef=ppo_cfg.shaping_coef,
            device=device,
            rng=rng,
            opponent_kind="league",
            num_envs=ppo_cfg.num_envs,
            board_shape="random",
            league_pool=league_pool,
            league_self_play_prob=league_self_play_prob,
        )
        stats = ppo_update(
            model=model,
            optimizer=optimizer,
            batch=batch,
            cfg=ppo_cfg,
            cl_cfg=cl_cfg,
            ewc_anchor=None,
            kl_anchor=kl_anchor,
            update_step=u,
        )
        if u % 15 == 0 and batch.win_rate >= league_gate_wr:
            league_pool.append(FrozenPolicyOpponent(model, device=device, deterministic=False))
            if len(league_pool) > 6:
                league_pool.pop(0)

        rec = {
            "update": u,
            "rollout_wr": round(batch.win_rate, 4),
            "mean_return": round(batch.mean_return, 4),
            "lr": round(cur_lr, 7),
            **stats,
        }
        rl_history.append(rec)
        if u == 1 or u == rl_updates or u % 10 == 0:
            print(
                f"  [RL] upd {u:3d}/{rl_updates} ({time.time() - t0:5.0f}s) | wr={batch.win_rate:.3f} "
                f"ret={batch.mean_return:+.3f} ent={stats['entropy']:.3f} "
                f"kl={stats['approx_kl']:.4f} clip={stats['clip_frac']:.3f} akl={stats['anchor_kl']:.4f}"
            )

        if u % 20 == 0 or u == rl_updates:
            ev_th, ev_mean = evaluate_all_theaters(
                model, device=device, n_games=eval_games, seed=seed + 7000 + u, board_shape="random"
            )
            eval_history.append({"update": u, "mean_wr": ev_mean, "per_theater": ev_th})
            marker = ""
            if ev_mean >= best_mean_wr:
                best_mean_wr = ev_mean
                best_per_theater = dict(ev_th)
                best_state = copy.deepcopy(model.state_dict())
                marker = " *BEST*"
            print(f"  [Eval @{u:3d}] {ev_th} | Mean WR = {ev_mean:.3f}{marker}")

    # Restore strictly best checkpoint and run final large-sample confirmation
    model.load_state_dict(best_state)
    final_wr, final_mean = evaluate_all_theaters(
        model, device=device, n_games=max(eval_games, 48), seed=seed + 9999, board_shape="random"
    )
    elapsed = round(time.time() - t0, 1)
    print(
        f"\n=== CHAMPION COMPLETE ({elapsed}s) | Stage-1 Distill={stage1_mean:.3f} "
        f"-> Best Post-RL={best_mean_wr:.3f} | Final 192-game Eval={final_mean:.3f} {final_wr} ==="
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"champion_ppo_seed{seed}.pt"
    torch.save(
        {
            "method": "champion_ppo",
            "obs_version": OBS_VERSION,
            "d_model": d_model,
            "n_transformer_layers": n_transformer_layers,
            "n_heads": 4,
            "condition_on_doctrine": True,
            "state_dict": model.state_dict(),
            "stage1_distill_mean_wr": stage1_mean,
            "final_eval_mean_wr": final_mean,
            "final_eval_per_theater": final_wr,
        },
        ckpt_path,
    )

    report = {
        "method": "champion_ppo",
        "recipe": "Stage 1: Multi-Doctrine 10-Site Policy Distillation -> Stage 2: KL-Safe League PPO",
        "seed": seed,
        "d_model": d_model,
        "n_transformer_layers": n_transformer_layers,
        "distill_samples": distill_samples,
        "distill_epochs": distill_epochs,
        "rl_updates": rl_updates,
        "rollout_steps": rollout_steps,
        "stage1_per_theater": stage1_wr,
        "stage1_mean_wr": stage1_mean,
        "best_post_rl_per_theater": best_per_theater,
        "best_post_rl_mean_wr": best_mean_wr,
        "final_eval_per_theater": final_wr,
        "final_eval_mean_wr": final_mean,
        "rl_gain_over_distill": round(final_mean - stage1_mean, 4),
        "elapsed_sec": elapsed,
        "distill_log": distill_log,
        "eval_history": eval_history,
        "rl_history": rl_history,
    }
    out_json = output_dir / f"run_champion_ppo_seed{seed}.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved Champion checkpoint -> {ckpt_path}")
    print(f"Saved Champion report     -> {out_json}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Two-Stage Champion PPO Commander.")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-transformer-layers", type=int, default=3)
    parser.add_argument("--distill-samples", type=int, default=32000)
    parser.add_argument("--distill-epochs", type=int, default=14)
    parser.add_argument("--rl-updates", type=int, default=80)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rl-lr", type=float, default=1.0e-4)
    parser.add_argument("--target-kl", type=float, default=0.015)
    parser.add_argument("--eval-games", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    train_champion(
        d_model=args.d_model,
        n_transformer_layers=args.n_transformer_layers,
        distill_samples=args.distill_samples,
        distill_epochs=args.distill_epochs,
        rl_updates=args.rl_updates,
        rollout_steps=args.rollout_steps,
        num_envs=args.num_envs,
        rl_lr=args.rl_lr,
        target_kl=args.target_kl,
        eval_games=args.eval_games,
        seed=args.seed,
        device_str=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
