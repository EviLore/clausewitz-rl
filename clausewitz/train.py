"""Sequential 4-theater Continual RL training and 4x4 forgetting-matrix CLI."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from clausewitz.cl.methods import (
    CL_METHODS,
    EWCAnchor,
    PolicyKLAnchor,
    apply_shrink_and_perturb,
)
from clausewitz.cl.metrics import compute_cl_metrics
from clausewitz.doctrine import THEATER_ORDER
from clausewitz.obs import OBS_VERSION
from clausewitz.maps import ALL_SITES, DEFAULT_BOARD_SHAPE
from clausewitz.rl.models import HexPolicyNet
from clausewitz.rl.ppo import (
    FrozenPolicyOpponent,
    PPOConfig,
    collect_rollout,
    evaluate_on_theater,
    ppo_update,
)


def get_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_continual_experiment(
    method: str = "naive_ppo",
    updates_per_theater: int = 60,
    rollout_steps: int = 2048,
    num_envs: int = 32,
    minibatch_size: int = 256,
    lr: float = 5e-4,
    shaping_coef: float = 1.0,
    ent_coef: float = 0.01,
    ent_coef_end: float | None = None,
    cosine_lr: bool = False,
    eval_games: int = 20,
    d_model: int = 96,
    n_transformer_layers: int = 2,
    seed: int = 42,
    device_str: str = "auto",
    opponent: str = "tactical",
    board_shape: str = DEFAULT_BOARD_SHAPE,
    output_dir: Path = Path("results"),
    save_suffix: str = "",
    league_self_play_prob: float = 0.50,
    league_gate_wr: float = 0.0,
    consolidation_updates: int = 0,
    init_checkpoint: Path | None = None,
    save_stages: bool = False,
) -> dict:
    """Train sequentially across all 4 theaters and log the 4x4 continual learning matrix."""
    if method not in CL_METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {list(CL_METHODS)}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device(device_str)
    cl_cfg = CL_METHODS[method]
    ppo_cfg = PPOConfig(
        rollout_steps=rollout_steps,
        num_envs=num_envs,
        minibatch_size=minibatch_size,
        lr=lr,
        shaping_coef=shaping_coef,
        ent_coef=ent_coef,
    )

    model = HexPolicyNet(
        d_model=d_model,
        n_transformer_layers=n_transformer_layers,
        n_heads=4,
        condition_on_doctrine=cl_cfg.condition_on_doctrine,
    ).to(device)
    if init_checkpoint is not None and init_checkpoint.exists():
        ckpt = torch.load(init_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Loaded initial RL weights from {init_checkpoint}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=ppo_cfg.lr, eps=1e-5)

    sfx = f"_{save_suffix}" if save_suffix else ""

    def save_weights(stage: str = "", **metrics) -> None:
        ckpt_dir = output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "method": f"{method}{sfx}{stage}",
                "obs_version": OBS_VERSION,
                "d_model": d_model,
                "n_transformer_layers": n_transformer_layers,
                "n_heads": 4,
                "condition_on_doctrine": cl_cfg.condition_on_doctrine,
                "state_dict": model.state_dict(),
                **metrics,
            },
            ckpt_dir / f"{method}{sfx}{stage}_seed{seed}.pt",
        )

    ewc_anchor = EWCAnchor()
    kl_anchor = PolicyKLAnchor()

    theaters = list(THEATER_ORDER)
    T = len(theaters)
    total_updates = max(1, T * updates_per_theater + max(0, int(consolidation_updates)))
    win_matrix = np.zeros((T, T), dtype=np.float64)

    def _apply_schedules(step_idx: int) -> None:
        frac = min(1.0, max(0.0, (step_idx - 1) / max(1, total_updates - 1)))
        if cosine_lr:
            min_lr = lr * 0.08
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
        if ent_coef_end is not None:
            ppo_cfg.ent_coef = float(ent_coef + (ent_coef_end - ent_coef) * frac)

    # Zero-shot untrained baseline for Forward Transfer (FWT)
    eval_opponent = "random" if opponent == "random" else "tactical"
    print(f"\n=== clausewitz-rl | method={method} | opp={opponent} | shape={board_shape} | device={device} | num_envs={num_envs} | seed={seed} ===")
    untrained = np.zeros(T, dtype=np.float64)
    for j, th in enumerate(theaters):
        ev = evaluate_on_theater(
            model, th, n_games=eval_games, device=device, seed=seed + 900 + j, opponent_kind=eval_opponent, board_shape=board_shape
        )
        untrained[j] = ev["win_rate"]
    print(f"Untrained win rates: {dict(zip(theaters, [round(float(x), 3) for x in untrained]))}")

    history: list[dict] = []
    plasticity_log: list[dict] = []
    prior_theaters: list[str] = []
    league_pool: list[object] = []
    global_update = 0
    t0 = time.time()

    for stage_idx, theater in enumerate(theaters):
        if stage_idx > 0 and (cl_cfg.shrink_factor < 1.0 or cl_cfg.perturb_scale > 0.0):
            apply_shrink_and_perturb(model, shrink=cl_cfg.shrink_factor, perturb=cl_cfg.perturb_scale)

        print(f"\n[Stage {stage_idx + 1}/{T}] Theater: {theater} (league_pool={len(league_pool)})")
        last_batch = None
        for u in range(1, updates_per_theater + 1):
            global_update += 1
            _apply_schedules(global_update)
            batch = collect_rollout(
                model=model,
                theater=theater,
                prior_theaters=prior_theaters,
                replay_prob=cl_cfg.replay_prob,
                rollout_steps=ppo_cfg.rollout_steps,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
                shaping_coef=ppo_cfg.shaping_coef,
                device=device,
                rng=rng,
                opponent_kind=opponent,
                num_envs=ppo_cfg.num_envs,
                board_shape=board_shape,
                league_pool=league_pool,
                league_self_play_prob=league_self_play_prob,
            )
            stats = ppo_update(
                model=model,
                optimizer=optimizer,
                batch=batch,
                cfg=ppo_cfg,
                cl_cfg=cl_cfg,
                ewc_anchor=ewc_anchor,
                kl_anchor=kl_anchor,
                update_step=global_update,
            )
            if opponent == "league" and u % 15 == 0 and batch.win_rate >= league_gate_wr:
                league_pool.append(FrozenPolicyOpponent(model, device=device, deterministic=False))
                if len(league_pool) > 6:
                    league_pool.pop(0)
            last_batch = batch
            rec = {
                "stage": stage_idx,
                "theater": theater,
                "update": global_update,
                "rollout_wr": round(batch.win_rate, 4),
                "mean_return": round(batch.mean_return, 4),
                **stats,
            }
            history.append(rec)
            if u == 1 or u == updates_per_theater or u % min(10, max(1, updates_per_theater // 4)) == 0:
                print(
                    f"  upd {u:3d}/{updates_per_theater} ({time.time() - t0:5.0f}s) | wr={batch.win_rate:.3f} "
                    f"ret={batch.mean_return:+.3f} ent={stats['entropy']:.3f} "
                    f"kl={stats['approx_kl']:.4f} clip={stats['clip_frac']:.3f}"
                )

        # Consolidate Continual Learning anchors at end of theater
        if last_batch is not None:
            if cl_cfg.ewc_coef > 0.0:
                ewc_anchor.consolidate(
                    model, last_batch.grids, last_batch.globals_v, last_batch.masks, last_batch.doctrines
                )
            if cl_cfg.kl_anchor_coef > 0.0:
                kl_anchor.record_theater(
                    model, last_batch.grids, last_batch.globals_v, last_batch.masks, last_batch.doctrines
                )

        # Evaluate across ALL theaters to fill row stage_idx of the 4x4 matrix
        row_res = {}
        for j, eval_th in enumerate(theaters):
            ev = evaluate_on_theater(
                model,
                eval_th,
                n_games=eval_games,
                device=device,
                seed=seed + 1000 * (stage_idx + 1) + j,
                opponent_kind=eval_opponent,
                board_shape=board_shape,
            )
            win_matrix[stage_idx, j] = ev["win_rate"]
            row_res[eval_th] = ev["win_rate"]
            if eval_th == theater:
                plasticity_log.append({
                    "stage": stage_idx,
                    "theater": theater,
                    "dormant_neuron_ratio": ev.get("dormant_neuron_ratio", 0.0),
                    "effective_rank": ev.get("effective_rank", 0.0),
                })

        print(f"  Eval after {theater}: {row_res}")
        if save_stages:
            save_weights(f"_stage{stage_idx + 1}", updates=global_update, theater=theater)
        prior_theaters.append(theater)

    cl_summary = compute_cl_metrics(win_matrix, untrained_scores=untrained)

    post_consolidation_wr: dict[str, float] | None = None
    if consolidation_updates > 0:
        print(f"\n[Consolidation] Multi-theater mixed pass ({consolidation_updates} updates, league_pool={len(league_pool)})")
        for u in range(1, consolidation_updates + 1):
            global_update += 1
            _apply_schedules(global_update)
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
                opponent_kind=opponent,
                num_envs=ppo_cfg.num_envs,
                board_shape=board_shape,
                league_pool=league_pool,
                league_self_play_prob=league_self_play_prob,
            )
            stats = ppo_update(
                model=model,
                optimizer=optimizer,
                batch=batch,
                cfg=ppo_cfg,
                cl_cfg=cl_cfg,
                ewc_anchor=ewc_anchor,
                kl_anchor=kl_anchor,
                update_step=global_update,
            )
            if opponent == "league" and u % 20 == 0 and batch.win_rate >= league_gate_wr:
                league_pool.append(FrozenPolicyOpponent(model, device=device, deterministic=False))
                if len(league_pool) > 6:
                    league_pool.pop(0)
            history.append({
                "stage": T,
                "theater": "all",
                "update": global_update,
                "rollout_wr": round(batch.win_rate, 4),
                "mean_return": round(batch.mean_return, 4),
                **stats,
            })
            if u == 1 or u == consolidation_updates or u % min(10, max(1, consolidation_updates // 4)) == 0:
                print(
                    f"  cons {u:3d}/{consolidation_updates} ({time.time() - t0:5.0f}s) | wr={batch.win_rate:.3f} "
                    f"ret={batch.mean_return:+.3f} ent={stats['entropy']:.3f} "
                    f"lr={optimizer.param_groups[0]['lr']:.1e}"
                )
        post_consolidation_wr = {}
        for j, eval_th in enumerate(theaters):
            ev = evaluate_on_theater(
                model,
                eval_th,
                n_games=eval_games,
                device=device,
                seed=seed + 9000 + j,
                opponent_kind=eval_opponent,
                board_shape=board_shape,
            )
            post_consolidation_wr[eval_th] = round(float(ev["win_rate"]), 4)
        mean_post = round(float(np.mean(list(post_consolidation_wr.values()))), 4)
        print(f"  Post-Consolidation Eval: {post_consolidation_wr} | Mean WR={mean_post:.3f}")

    elapsed = round(time.time() - t0, 1)
    print(f"\nCL Summary ({method}, {elapsed}s): {json.dumps(cl_summary)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "method": method,
        "seed": seed,
        "opponent": opponent,
        "updates_per_theater": updates_per_theater,
        "consolidation_updates": consolidation_updates,
        "rollout_steps": rollout_steps,
        "d_model": d_model,
        "n_transformer_layers": n_transformer_layers,
        "theaters": theaters,
        "untrained_win_rates": [round(float(x), 4) for x in untrained],
        "win_matrix": [[round(float(v), 4) for v in row] for row in win_matrix],
        "cl_metrics": cl_summary,
        "post_consolidation_win_rates": post_consolidation_wr,
        "post_consolidation_mean_wr": (
            round(float(np.mean(list(post_consolidation_wr.values()))), 4) if post_consolidation_wr else None
        ),
        "plasticity": plasticity_log,
        "elapsed_sec": elapsed,
        "history": history,
    }
    out_json = output_dir / f"run_{method}{sfx}_seed{seed}.json"
    out_json.write_text(json.dumps(report, indent=2))

    save_weights(cl_metrics=cl_summary, post_consolidation_win_rates=post_consolidation_wr)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sequential 4-theater Continual RL experiments.")
    parser.add_argument("--method", choices=list(CL_METHODS), default="naive_ppo")
    parser.add_argument("--updates-per-theater", type=int, default=60)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--shaping-coef", type=float, default=1.0)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--ent-coef-end", type=float, default=None)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-transformer-layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--opponent", choices=["tactical", "random", "league"], default="tactical")
    parser.add_argument("--board-shape", choices=[*ALL_SITES, "random", "random_all"], default=DEFAULT_BOARD_SHAPE)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--save-suffix", default="", help="Optional suffix appended to run JSON and checkpoint names (e.g. 'league')")
    parser.add_argument("--league-self-play-prob", type=float, default=0.50)
    parser.add_argument("--league-gate-wr", type=float, default=0.0)
    parser.add_argument("--consolidation-updates", type=int, default=0)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--save-stages", action="store_true", help="Save an additional comparison checkpoint after each theater")
    args = parser.parse_args()

    run_continual_experiment(
        method=args.method,
        updates_per_theater=args.updates_per_theater,
        rollout_steps=args.rollout_steps,
        num_envs=args.num_envs,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        shaping_coef=args.shaping_coef,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        cosine_lr=args.cosine_lr,
        eval_games=args.eval_games,
        d_model=args.d_model,
        n_transformer_layers=args.n_transformer_layers,
        seed=args.seed,
        device_str=args.device,
        opponent=args.opponent,
        board_shape=args.board_shape,
        output_dir=args.output_dir,
        save_suffix=args.save_suffix,
        league_self_play_prob=args.league_self_play_prob,
        league_gate_wr=args.league_gate_wr,
        consolidation_updates=args.consolidation_updates,
        init_checkpoint=args.init_checkpoint,
        save_stages=args.save_stages,
    )


if __name__ == "__main__":
    main()
