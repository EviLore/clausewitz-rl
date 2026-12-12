"""Apple Silicon MLX Continual Vision-Language GRPO for Qwen3.5-4B General Staff.

Post-trains ``mlx-community/Qwen3.5-4B-MLX-4bit`` via LoRA + full-episode verifiable
Dr. GRPO + zero-memory Base-KL & Prior-Stage-KL Continual Learning directly on rendered
Fog-of-War tactical hex maps across all 4 sequential Clausewitzian campaigns, with a
matched Text-Only ablation mode (``--no-vision``) on the exact same VLM weights.

Usage:
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv/bin/python -u -m clausewitz.llm.vlm_grpo_cl \
        --model mlx-community/Qwen3.5-4B-MLX-4bit \
        --steps-per-theater 6 \
        --group-size 4 \
        --eval-games 4 \
        --board-shape random
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from clausewitz.cl.metrics import compute_cl_metrics
from clausewitz.doctrine import THEATER_ORDER
from clausewitz.game import WargameEnv
from clausewitz.llm.grpo_cl import (
    LLM_CL_METHODS,
    compute_group_advantages,
    sample_battle_snapshot,
    save_lora_adapter,
    score_order_completion,
)
from clausewitz.llm.prompting import SYSTEM_PROMPT, serialize_staff_briefing
from clausewitz.llm.vision import (
    VISION_SYSTEM_PROMPT,
    MLXVLMStaffBackend,
    VisionStaffAgent,
    render_tactical_map,
)
from clausewitz.maps import BOARD_SHAPE_ORDER, DEFAULT_BOARD_SHAPE
from clausewitz.opponents import TacticalBot


def evaluate_vlm_staff_on_theater(
    agent: VisionStaffAgent,
    theater: str,
    n_games: int = 4,
    seed: int = 0,
    board_shape: str = DEFAULT_BOARD_SHAPE,
) -> dict[str, float]:
    """Evaluate a VisionStaffAgent over balanced P0/P1 games vs. TacticalBot."""
    rng = np.random.default_rng(seed)
    score_sum = 0.0
    wins = draws = losses = 0
    for g in range(n_games):
        env = WargameEnv(doctrine=theater, seed=int(rng.integers(1 << 30)), board_shape=board_shape)
        side = g % 2
        opp = TacticalBot(aggression=1.0, noise=0.10, seed=int(rng.integers(1 << 30)))
        while not env.done:
            if env.current_player == side:
                env.step(agent.act(env))
            else:
                env.step(opp.act(env))
        out = env.outcome(side)
        if out > 0:
            wins += 1
            score_sum += 1.0
        elif out == 0:
            draws += 1
            score_sum += 0.5
        else:
            losses += 1
    return {
        "win_rate": round(score_sum / max(n_games, 1), 4),
        "wins": wins,
        "draws": draws,
        "losses": losses,
    }


def run_vlm_continual_grpo(
    model_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    method: str = "outcome_base_kl_grpo",
    use_vision: bool = True,
    corps_checkpoint: Path | None = Path("results/checkpoints/doctrine_conditioned_ppo_seed42.pt"),
    steps_per_theater: int = 6,
    group_size: int = 4,
    eval_games: int = 4,
    lora_rank: int = 8,
    lora_layers: int = 8,
    lora_scale: float | None = None,
    min_max_reward: float = -1e9,
    lr: float = 4e-6,
    max_tokens: int = 160,
    temperature: float = 0.70,
    lookahead_turns: int = 0,
    rollouts_per_completion: int = 2,
    board_shape: str = "random",
    seed: int = 42,
    output_dir: Path = Path("results/vlm_cl"),
) -> dict:
    """Run sequential 4-campaign Continual Vision-Language LoRA-GRPO on Apple Silicon MLX."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.trainer.peft.adapter_utils import linear_to_lora_layers
    from mlx_vlm.trainer.vlm.grpo.loss import completion_logps
    from mlx_vlm.trainer.vlm.grpo.trainer import _cache_frozen_vision
    from mlx_vlm.utils import prepare_inputs

    if method not in LLM_CL_METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {list(LLM_CL_METHODS)}")
    cl_cfg = LLM_CL_METHODS[method]
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)

    backend = MLXVLMStaffBackend(model_id=model_id, use_vision=use_vision)
    model, processor, config = backend.model, backend.processor, backend.config
    tokenizer = getattr(processor, "tokenizer", processor)

    # Freeze entire VLM (including vision_tower) and attach LoRA to language backbone
    model.freeze()
    scale_val = float(lora_scale) if lora_scale is not None else float(lora_rank * 2)
    lora_cfg = {"rank": int(lora_rank), "scale": scale_val, "dropout": 0.0}
    target_lm = getattr(model, "language_model", model)
    linear_to_lora_layers(target_lm, num_layers=int(lora_layers), config=lora_cfg)
    optimizer = optim.AdamW(learning_rate=lr)

    ckpt_path = corps_checkpoint if (corps_checkpoint is not None and corps_checkpoint.exists()) else None
    vlm_agent = VisionStaffAgent(
        backend=backend,
        corps_checkpoint=ckpt_path,
        use_vision=use_vision,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
    )

    # Snapshot initial LoRA weights (lora_b == 0 -> exact frozen pretrained VLM base model)
    base_weights: dict[str, mx.array] = {
        k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())
    }
    anchor_weights: dict[str, mx.array] = {k: mx.array(v) for k, v in base_weights.items()}

    def _prepare_prompt_inputs(briefing: str, img_path: Path | None) -> tuple[dict, int]:
        sys_p = VISION_SYSTEM_PROMPT if (use_vision and img_path is not None) else SYSTEM_PROMPT
        prompt_text = f"{sys_p}\n\n{briefing}"
        images = [str(img_path)] if (use_vision and img_path is not None) else []
        try:
            formatted = apply_chat_template(
                processor, config, prompt_text, num_images=len(images), enable_thinking=False
            )
        except TypeError:
            formatted = apply_chat_template(
                processor, config, prompt_text, num_images=len(images)
            )
        img_tok_idx = getattr(config, "image_token_index", None)
        if img_tok_idx is None:
            img_tok_idx = getattr(config, "image_token_id", None)
        raw_inputs = prepare_inputs(
            processor,
            images=images if images else None,
            prompts=formatted,
            image_token_index=img_tok_idx,
            return_tensors="mlx",
        )
        # Squeeze batch dim for _cache_frozen_vision compatibility, then re-batch per completion
        norm_inputs = {}
        for k, v in raw_inputs.items():
            if hasattr(v, "ndim") and k in ("input_ids", "attention_mask") and v.ndim == 2 and v.shape[0] == 1:
                norm_inputs[k] = v[0]
            else:
                norm_inputs[k] = v
        cached_row = _cache_frozen_vision(model, [{"inputs": norm_inputs}])[0]
        p_inputs = cached_row["inputs"]
        start_idx = int(p_inputs["input_ids"].size) - 1
        return p_inputs, start_idx

    def _build_completion_batch(p_inputs: dict, comp_ids: list[int]) -> dict:
        prompt_1d = p_inputs["input_ids"]
        comp_1d = mx.array(comp_ids, dtype=prompt_1d.dtype)
        full_ids = mx.concatenate([prompt_1d, comp_1d])[None, :]
        batch = dict(p_inputs)
        batch["input_ids"] = full_ids
        batch["attention_mask"] = mx.ones_like(full_ids)
        return batch

    def _eval_lps_with_weights(
        w_dict: dict[str, mx.array],
        batches: list[dict],
        start_idx: int,
    ) -> list[mx.array]:
        saved = {k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())}
        model.update(tree_unflatten(list(w_dict.items())))
        lps = [mx.stop_gradient(completion_logps(model, b, start_idx).squeeze(0)) for b in batches]
        mx.eval(*lps)
        model.update(tree_unflatten(list(saved.items())))
        return lps

    theaters = list(THEATER_ORDER)
    T = len(theaters)
    win_matrix = np.zeros((T, T), dtype=np.float64)
    untrained = np.zeros(T, dtype=np.float64)
    prior_theaters: list[str] = []
    history: list[dict] = []
    mode_tag = "vision" if use_vision else "text"
    t0 = time.time()

    print(
        f"\n=== clausewitz-rl Continual VLM-GRPO | model={model_id} | mode={mode_tag} | "
        f"method={method} | shape={board_shape} ==="
    )

    if eval_games > 0:
        for j, ev_th in enumerate(theaters):
            ev = evaluate_vlm_staff_on_theater(
                vlm_agent, ev_th, n_games=eval_games, seed=seed + 900 + j, board_shape=board_shape
            )
            untrained[j] = ev["win_rate"]
        print(f"Untrained VLM ({mode_tag}) win rates: {dict(zip(theaters, [round(float(x), 3) for x in untrained]))}")

    for stage_idx, theater in enumerate(theaters):
        print(f"\n[Stage {stage_idx + 1}/{T}] Theater: {theater} (mode={mode_tag})")
        for step in range(1, steps_per_theater + 1):
            if prior_theaters and cl_cfg.replay_prob > 0.0 and float(rng.random()) < cl_cfg.replay_prob:
                th = prior_theaters[int(rng.integers(len(prior_theaters)))]
            else:
                th = theater

            env_snap, side = sample_battle_snapshot(th, board_shape=board_shape, rng=rng, corps_agent=vlm_agent)
            briefing = serialize_staff_briefing(env_snap, player=side)

            with tempfile.TemporaryDirectory() as td:
                img_path: Path | None = None
                if use_vision:
                    img_path = Path(td) / "map.png"
                    render_tactical_map(env_snap, player=side, out_path=img_path, show_fog=True, dpi=100)

                p_inputs, start_idx = _prepare_prompt_inputs(briefing, img_path)

                comp_ids_list: list[list[int]] = []
                rewards: list[float] = []
                valid_count = 0
                rollout_seed = int(rng.integers(1 << 30))

                for _ in range(group_size):
                    if use_vision and img_path is not None:
                        raw = backend.generate_with_image(
                            VISION_SYSTEM_PROMPT, briefing, image_path=img_path, max_tokens=max_tokens, temperature=temperature
                        )
                    else:
                        raw = backend.generate(SYSTEM_PROMPT, briefing, max_tokens=max_tokens, temperature=temperature)
                    c_ids = tokenizer.encode(raw, add_special_tokens=False)
                    if not c_ids:
                        c_ids = [getattr(tokenizer, "eos_token_id", None) or 0]
                    rew, meta = score_order_completion(
                        env_snap,
                        side,
                        raw,
                        vlm_agent,
                        seed=rollout_seed,
                        lookahead_turns=lookahead_turns,
                        n_rollouts=rollouts_per_completion,
                    )
                    comp_ids_list.append(c_ids)
                    rewards.append(rew)
                    valid_count += int(meta["valid_format"])

                adv = compute_group_advantages(rewards, min_std=0.35 if method == "grounded_vlm_grpo" else 0.25)
                rew_span = float(max(rewards) - min(rewards)) if rewards else 0.0
                max_rew = float(max(rewards)) if rewards else -1e9

                if rew_span < 0.10 or max_rew < min_max_reward:
                    grad_norm = 0.0
                else:
                    batches = [_build_completion_batch(p_inputs, c_ids) for c_ids in comp_ids_list]
                    old_lps = [mx.stop_gradient(completion_logps(model, b, start_idx).squeeze(0)) for b in batches]
                    mx.eval(*old_lps)
                    base_lps = (
                        _eval_lps_with_weights(base_weights, batches, start_idx)
                        if cl_cfg.base_kl_coef > 0.0
                        else None
                    )
                    prev_lps = (
                        _eval_lps_with_weights(anchor_weights, batches, start_idx)
                        if (cl_cfg.kl_anchor_coef > 0.0 and stage_idx > 0)
                        else None
                    )

                    def single_loss_fn(m, idx: int):
                        cur_lp = completion_logps(m, batches[idx], start_idx).squeeze(0)
                        old_lp = old_lps[idx]
                        ratio = mx.exp(mx.clip(cur_lp - old_lp, -5.0, 5.0))
                        a_i = float(adv[idx])
                        clipped = mx.clip(ratio, 0.80, 1.20)
                        loss = -mx.mean(mx.minimum(ratio * a_i, clipped * a_i))
                        if base_lps is not None:
                            log_r_b = base_lps[idx] - cur_lp
                            loss = loss + cl_cfg.base_kl_coef * mx.mean(mx.exp(mx.clip(log_r_b, -5.0, 5.0)) - log_r_b - 1.0)
                        if prev_lps is not None:
                            log_r_p = prev_lps[idx] - cur_lp
                            loss = loss + cl_cfg.kl_anchor_coef * mx.mean(mx.exp(mx.clip(log_r_p, -5.0, 5.0)) - log_r_p - 1.0)
                        if cl_cfg.lora_anchor_l2 > 0.0 and stage_idx > 0:
                            l2_terms = [
                                mx.mean((v - anchor_weights[k]) ** 2)
                                for k, v in tree_flatten(m.trainable_parameters())
                                if k in anchor_weights
                            ]
                            if l2_terms:
                                loss = loss + cl_cfg.lora_anchor_l2 * mx.mean(mx.stack(l2_terms))
                        return loss

                    val_grad_fn = nn.value_and_grad(model, single_loss_fn)
                    model.train()
                    try:
                        from mlx.utils import tree_map

                        acc_grads = None
                        n_b = len(batches)
                        for b_idx in range(n_b):
                            l_i, g_i = val_grad_fn(model, b_idx)
                            mx.eval(l_i, g_i)
                            if acc_grads is None:
                                acc_grads = tree_map(lambda x: x / float(n_b), g_i)
                            else:
                                acc_grads = tree_map(lambda a, b: a + b / float(n_b), acc_grads, g_i)
                            mx.eval(acc_grads)
                        grads, grad_norm_mx = optim.clip_grad_norm(acc_grads, max_norm=1.0)
                        grad_norm = float(grad_norm_mx.item())
                        optimizer.update(model, grads)
                        mx.eval(model.parameters(), optimizer.state)
                    finally:
                        model.eval()

            rec = {
                "stage": stage_idx,
                "theater": theater,
                "step": step,
                "mean_reward": round(float(np.mean(rewards)), 4),
                "max_reward": round(float(np.max(rewards)), 4),
                "valid_frac": round(valid_count / max(group_size, 1), 3),
                "grad_norm": round(grad_norm, 4),
            }
            history.append(rec)
            print(
                f"  step {step:2d}/{steps_per_theater} | rew={rec['mean_reward']:+.3f} "
                f"(max {rec['max_reward']:+.3f}) | valid={rec['valid_frac']:.2f} | gnorm={rec['grad_norm']:.4f}"
            )

        anchor_weights = {k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())}
        mx.eval(*anchor_weights.values())

        if eval_games > 0:
            row = {}
            for j, ev_th in enumerate(theaters):
                ev = evaluate_vlm_staff_on_theater(
                    vlm_agent, ev_th, n_games=eval_games, seed=seed + 1000 * (stage_idx + 1) + j, board_shape=board_shape
                )
                win_matrix[stage_idx, j] = ev["win_rate"]
                row[ev_th] = ev["win_rate"]
            print(f"  Eval after {theater}: {row}")
        prior_theaters.append(theater)

    final_adapter = output_dir / "adapters" / f"{Path(model_id).name}_{mode_tag}_{method}_seed{seed}"
    save_lora_adapter(model, final_adapter, lora_layers, lora_cfg)

    cl_summary = compute_cl_metrics(win_matrix, untrained_scores=untrained if eval_games > 0 else None)
    elapsed = round(time.time() - t0, 1)
    report = {
        "model_id": model_id,
        "mode": mode_tag,
        "use_vision": use_vision,
        "method": method,
        "board_shape": board_shape,
        "seed": seed,
        "steps_per_theater": steps_per_theater,
        "group_size": group_size,
        "adapter_path": str(final_adapter),
        "theaters": theaters,
        "untrained_win_rates": [round(float(x), 4) for x in untrained],
        "win_matrix": [[round(float(v), 4) for v in row] for row in win_matrix],
        "cl_metrics": cl_summary,
        "elapsed_sec": elapsed,
        "history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_json = output_dir / f"vlm_cl_{mode_tag}_{method}_seed{seed}.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nContinual VLM-GRPO ({mode_tag}) Complete ({elapsed}s) | adapter={final_adapter} | CL={json.dumps(cl_summary)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Continual Vision-Language GRPO for Qwen3.5-4B General Staff.")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    parser.add_argument("--method", choices=list(LLM_CL_METHODS), default="outcome_base_kl_grpo")
    parser.add_argument("--no-vision", action="store_true", help="Run matched Text-Only Continual GRPO on the same VLM weights")
    parser.add_argument("--corps-checkpoint", type=Path, default=Path("results/checkpoints/doctrine_conditioned_ppo_seed42.pt"))
    parser.add_argument("--steps-per-theater", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--eval-games", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-layers", type=int, default=8)
    parser.add_argument("--lora-scale", type=float, default=None)
    parser.add_argument("--min-max-reward", type=float, default=-1e9)
    parser.add_argument("--lr", type=float, default=4e-6)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.70)
    parser.add_argument("--lookahead-turns", type=int, default=0)
    parser.add_argument("--rollouts-per-completion", type=int, default=2)
    parser.add_argument("--board-shape", choices=[*BOARD_SHAPE_ORDER, "random"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/vlm_cl"))
    args = parser.parse_args()

    run_vlm_continual_grpo(
        model_id=args.model,
        method=args.method,
        use_vision=not args.no_vision,
        corps_checkpoint=args.corps_checkpoint,
        steps_per_theater=args.steps_per_theater,
        group_size=args.group_size,
        eval_games=args.eval_games,
        lora_rank=args.lora_rank,
        lora_layers=args.lora_layers,
        lora_scale=args.lora_scale,
        min_max_reward=args.min_max_reward,
        lr=args.lr,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        lookahead_turns=args.lookahead_turns,
        rollouts_per_completion=args.rollouts_per_completion,
        board_shape=args.board_shape,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
