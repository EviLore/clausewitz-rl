"""Apple Silicon MLX Continual Vision-Language GRPO for Qwen3.5-4B General Staff.

Post-trains ``mlx-community/Qwen3.5-4B-MLX-4bit`` via LoRA + full-episode verifiable
Dr. GRPO + Base-KL & Prior-Stage-KL Continual Learning directly on rendered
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
import tempfile
from pathlib import Path

from clausewitz.llm.evaluation import checkpoint_info, evaluate_staff_on_theater as evaluate_vlm_staff_on_theater
from clausewitz.llm.grpo_cl import LLM_CL_METHODS, train_staff
from clausewitz.llm.prompting import serialize_staff_briefing
from clausewitz.llm.vision import (
    VISION_SYSTEM_PROMPT,
    MLXVLMStaffBackend,
    VisionStaffAgent,
    render_tactical_map,
)
from clausewitz.maps import BOARD_SHAPE_ORDER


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
    temperature: float = 1.0,
    lookahead_turns: int = 0,
    rollouts_per_completion: int = 2,
    board_shape: str = "random",
    seed: int = 42,
    output_dir: Path = Path("results/phase0/vlm_cl"),
) -> dict:
    """Run sequential 4-campaign Continual Vision-Language LoRA-GRPO on Apple Silicon MLX."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.generate import generate_step
    from mlx_vlm.sample_utils import clamp_temperature
    from mlx_vlm.trainer.peft.adapter_utils import linear_to_lora_layers
    from mlx_vlm.trainer.vlm.cross_entropy.runtime import forward_vlm_logits
    from mlx_vlm.trainer.vlm.grpo.loss import completion_logps
    from mlx_vlm.trainer.vlm.grpo.trainer import _cache_frozen_vision
    from mlx_vlm.utils import prepare_inputs

    from clausewitz.llm.policy_gradient import sample_reply, validate_training

    validate_training(temperature, group_size, eval_games, lora_layers, max_tokens, rollouts_per_completion)
    checkpoint_info(corps_checkpoint)
    temperature = clamp_temperature(temperature)
    cfg = LLM_CL_METHODS[method]
    mx.random.seed(seed)
    backend = MLXVLMStaffBackend(model_id=model_id, use_vision=use_vision)
    model, processor = backend.model, backend.processor
    tokenizer = getattr(processor, "tokenizer", processor)
    model.freeze()
    scale = float(lora_scale) if lora_scale is not None else float(lora_rank * 2)
    lora_cfg = {"rank": lora_rank, "scale": scale, "dropout": 0.0}
    linear_to_lora_layers(model.language_model, num_layers=lora_layers, config=lora_cfg)
    agent = VisionStaffAgent(
        backend=backend, corps_checkpoint=corps_checkpoint, use_vision=use_vision,
        temperature=temperature, max_tokens=max_tokens, seed=seed,
    )

    def sample_group(env, side):
        briefing = serialize_staff_briefing(env, side)
        with tempfile.TemporaryDirectory() as td:
            images = []
            if use_vision:
                images.append(str(render_tactical_map(env, side, Path(td) / "map.png")))
            prompt = backend.format_prompt(VISION_SYSTEM_PROMPT, briefing, len(images))
            inputs = prepare_inputs(
                processor, images=images or None, prompts=prompt,
                image_token_index=getattr(model.config, "image_token_index", None),
                return_tensors="mlx",
            )
        # Use one processor output for generation and scoring. The MLX helper
        # bypasses caching if any vision parameters require gradients.
        inputs = _cache_frozen_vision(model, [{"inputs": inputs}])[0]["inputs"]
        ids = inputs["input_ids"]
        mask = inputs.get("attention_mask", mx.ones_like(ids))
        media = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "pixel_values")}
        draws, batches = [], []
        for _ in range(group_size):
            stream = generate_step(
                ids, model, inputs.get("pixel_values"), mask, max_tokens=max_tokens,
                temperature=temperature, top_k=0, top_p=1.0, **media,
            )
            raw, trace = sample_reply(tokenizer, stream, temperature)
            draws.append((raw, trace))
            full = mx.concatenate([ids, mx.array([trace["token_ids"]], dtype=ids.dtype)], axis=1)
            batches.append(dict(inputs, input_ids=full, attention_mask=mx.ones_like(full)))

        def score(m, i):
            start = ids.shape[1] - 1
            batch = batches[i]
            if temperature == 1.0:
                # Project only completion tokens on supported Qwen models.
                return completion_logps(m, batch, start)[0]
            full = batch["input_ids"]
            logits = forward_vlm_logits(m, full[:, :-1], batch["attention_mask"][:, :-1], batch)
            logits = logits[:, start:, :] / temperature
            return -nn.losses.cross_entropy(logits, full[:, start + 1:], reduction="none")[0]

        return draws, score

    return train_staff(
        agent, sample_group, cfg, model_id=model_id, output_dir=output_dir,
        steps_per_theater=steps_per_theater, group_size=group_size, eval_games=eval_games,
        board_shape=board_shape, lora_cfg=lora_cfg, lora_layers=lora_layers, lr=lr,
        lookahead_turns=lookahead_turns, rollouts_per_completion=rollouts_per_completion,
        mode="vision" if use_vision else "text", min_max_reward=min_max_reward,
    )


def main() -> None:
    import torch
    torch.set_num_threads(1)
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
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lookahead-turns", type=int, default=0)
    parser.add_argument("--rollouts-per-completion", type=int, default=2)
    parser.add_argument("--board-shape", choices=[*BOARD_SHAPE_ORDER, "random"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase0/vlm_cl"))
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
