"""Apple Silicon MLX LoRA + GRPO + Continual RL trainer for open-weight General Staff LLMs.

Post-trains open-weight models (e.g., ``mlx-community/Qwen3-1.7B-4bit`` or
``mlx-community/Qwen3-4B-4bit``) sequentially across the 4 Clausewitzian campaigns
(and optionally all 10 historical battle-site shapes) using Group Relative Policy
Optimization (GRPO) with verifiable wargame rollout rewards.

Example:
    .venv/bin/python -m clausewitz.llm.grpo_cl \
        --model mlx-community/Qwen3-1.7B-4bit \
        --method kl_anchored_grpo \
        --steps-per-theater 12 \
        --group-size 4 \
        --board-shape random
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clausewitz.cl.metrics import compute_cl_metrics
from clausewitz.doctrine import THEATER_ORDER
from clausewitz.game import WargameEnv
from clausewitz.llm.commander import HierarchicalStaffAgent, MLXStaffBackend
from clausewitz.llm.prompting import SYSTEM_PROMPT, parse_operational_order, serialize_staff_briefing
from clausewitz.maps import BOARD_SHAPE_ORDER, DEFAULT_BOARD_SHAPE
from clausewitz.opponents import TacticalBot


@dataclass(frozen=True)
class LLMCLConfig:
    name: str
    replay_prob: float = 0.0
    kl_anchor_coef: float = 0.02      # Schulman KL penalty vs base / prior-stage adapter
    lora_anchor_l2: float = 0.0       # quadratic L2 consolidation toward prior-stage LoRA weights


LLM_CL_METHODS: dict[str, LLMCLConfig] = {
    "naive_grpo": LLMCLConfig(name="naive_grpo", replay_prob=0.0, kl_anchor_coef=0.01, lora_anchor_l2=0.0),
    "replay_grpo": LLMCLConfig(name="replay_grpo", replay_prob=0.30, kl_anchor_coef=0.02, lora_anchor_l2=0.0),
    "kl_anchored_grpo": LLMCLConfig(
        name="kl_anchored_grpo",
        replay_prob=0.25,
        kl_anchor_coef=0.05,
        lora_anchor_l2=0.02,
    ),
}


def sample_battle_snapshot(
    theater: str,
    board_shape: str,
    rng: np.random.Generator,
    corps_agent: HierarchicalStaffAgent,
    warmup_turns: int | None = None,
) -> tuple[WargameEnv, int]:
    """Generate a mid-campaign Fog-of-War snapshot at the start of ``side``'s turn."""
    env = WargameEnv(doctrine=theater, seed=int(rng.integers(1 << 30)), board_shape=board_shape)
    side = int(rng.integers(2))
    opp = TacticalBot(aggression=1.0, noise=0.15, seed=int(rng.integers(1 << 30)))
    target_turn = int(warmup_turns) if warmup_turns is not None else int(rng.integers(1, 5))

    while not env.done and env.turn < target_turn:
        if env.current_player == side:
            # Advance using neutral corps policy during warmup
            env.step(corps_agent.act_with_order(env, corps_agent.current_order))
        else:
            env.step(opp.act(env))

    while not env.done and env.current_player != side:
        env.step(opp.act(env))

    if env.done:
        # Fallback cleanly to turn 1 start if warmup ended early
        env = WargameEnv(doctrine=theater, seed=int(rng.integers(1 << 30)), board_shape=board_shape)
        side = 0
    return env, side


def score_order_completion(
    env: WargameEnv,
    side: int,
    raw_completion: str,
    corps_agent: HierarchicalStaffAgent,
    seed: int = 0,
    lookahead_turns: int = 2,
) -> tuple[float, dict]:
    """Roll out a candidate General Staff completion in a cloned env for verifiable reward."""
    order = parse_operational_order(raw_completion)
    format_reward = 0.20 if order.valid_format else -0.40
    think_bonus = 0.05 if (order.valid_format and len(order.thinking) >= 24) else 0.0

    sim = copy.deepcopy(env)
    sim.rng = np.random.default_rng(seed)
    opp = TacticalBot(aggression=1.0, noise=0.12, seed=seed + 7)
    start_pot = sim.potential(side)
    start_turn = sim.turn

    while not sim.done and (sim.turn - start_turn) < lookahead_turns:
        if sim.current_player == side:
            sim.step(corps_agent.act_with_order(sim, order))
        else:
            sim.step(opp.act(sim))

    delta_pot = sim.potential(side) - start_pot
    term = sim.outcome(side) if sim.done else 0.0
    reward = float(format_reward + think_bonus + 2.5 * delta_pot + term)
    return reward, {
        "valid_format": order.valid_format,
        "posture": order.posture,
        "sector": order.sector,
        "priority": order.priority,
        "delta_pot": round(float(delta_pot), 4),
        "terminal": float(term),
    }


def compute_group_advantages(rewards: list[float]) -> np.ndarray:
    """Standard GRPO group-relative normalized advantages."""
    arr = np.asarray(rewards, dtype=np.float32)
    std = float(arr.std())
    if std < 1e-6:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / (std + 1e-6)


def save_lora_adapter(model, adapter_dir: Path, num_layers: int, lora_cfg: dict) -> Path:
    """Save MLX LoRA weights in standard ``mlx-lm`` adapter directory format."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "fine_tune_type": "lora",
        "num_layers": int(num_layers),
        "lora_parameters": dict(lora_cfg),
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    trainable = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), trainable)
    return adapter_dir


def evaluate_staff_on_theater(
    agent: HierarchicalStaffAgent,
    theater: str,
    n_games: int = 4,
    seed: int = 0,
    board_shape: str = DEFAULT_BOARD_SHAPE,
) -> dict[str, float]:
    """Evaluate a General Staff LLM agent over balanced P0/P1 games vs. TacticalBot."""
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


def run_llm_continual_grpo(
    model_id: str = "mlx-community/Qwen3-1.7B-4bit",
    method: str = "kl_anchored_grpo",
    corps_checkpoint: Path | None = Path("results/checkpoints/doctrine_conditioned_ppo_seed42.pt"),
    steps_per_theater: int = 8,
    group_size: int = 4,
    eval_games: int = 4,
    lora_rank: int = 8,
    lora_layers: int = 12,
    lr: float = 2e-5,
    max_tokens: int = 160,
    temperature: float = 0.75,
    board_shape: str = DEFAULT_BOARD_SHAPE,
    seed: int = 42,
    output_dir: Path = Path("results/llm"),
) -> dict:
    """Run sequential 4-campaign MLX LoRA + GRPO post-training on Apple Silicon."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    if method not in LLM_CL_METHODS:
        raise ValueError(f"Unknown LLM CL method {method!r}; choose from {list(LLM_CL_METHODS)}")
    cl_cfg = LLM_CL_METHODS[method]
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)

    backend = MLXStaffBackend(model_id=model_id)
    model, tokenizer = backend.model, backend.tokenizer

    lora_cfg = {"rank": int(lora_rank), "scale": float(lora_rank * 2), "dropout": 0.0}
    model.freeze()
    linear_to_lora_layers(model, num_layers=lora_layers, config=lora_cfg)
    optimizer = optim.AdamW(learning_rate=lr)

    ckpt_path = corps_checkpoint if (corps_checkpoint is not None and corps_checkpoint.exists()) else None
    corps_agent = HierarchicalStaffAgent(
        backend=backend,
        corps_checkpoint=ckpt_path,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
    )

    def _seq_completion_logprobs(prompt_ids: list[int], comp_ids: list[int]) -> mx.array:
        full = mx.array([prompt_ids + comp_ids], dtype=mx.int32)
        logits = model(full[:, :-1])  # [1, L-1, V]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = full[:, 1:]
        p_len = len(prompt_ids)
        comp_start = max(p_len - 1, 0)
        comp_lp = log_probs[0, comp_start:, :]
        comp_tgt = targets[0, comp_start:]
        chosen = mx.take_along_axis(comp_lp, comp_tgt[:, None], axis=-1).squeeze(-1)
        return chosen  # [len(comp_ids)]

    anchor_weights: dict[str, mx.array] = {
        k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())
    }

    theaters = list(THEATER_ORDER)
    T = len(theaters)
    win_matrix = np.zeros((T, T), dtype=np.float64)
    prior_theaters: list[str] = []
    history: list[dict] = []
    t0 = time.time()

    print(
        f"\n=== clausewitz-rl MLX-GRPO | model={model_id} | method={method} | "
        f"shape={board_shape} | corps={ckpt_path.name if ckpt_path else 'TacticalBot'} ==="
    )

    for stage_idx, theater in enumerate(theaters):
        print(f"\n[Stage {stage_idx + 1}/{T}] Theater: {theater}")
        for step in range(1, steps_per_theater + 1):
            if prior_theaters and cl_cfg.replay_prob > 0.0 and float(rng.random()) < cl_cfg.replay_prob:
                th = prior_theaters[int(rng.integers(len(prior_theaters)))]
            else:
                th = theater

            env_snap, side = sample_battle_snapshot(th, board_shape=board_shape, rng=rng, corps_agent=corps_agent)
            briefing = serialize_staff_briefing(env_snap, player=side)
            prompt_str = backend.format_prompt(SYSTEM_PROMPT, briefing)
            prompt_ids = tokenizer.encode(prompt_str)

            # 1. Sample a group of G completions + score with verifiable wargame rollouts
            comp_ids_list: list[list[int]] = []
            rewards: list[float] = []
            valid_count = 0
            rollout_seed = int(rng.integers(1 << 30))
            for _ in range(group_size):
                raw = backend.generate(SYSTEM_PROMPT, briefing, max_tokens=max_tokens, temperature=temperature)
                c_ids = tokenizer.encode(raw, add_special_tokens=False)
                if not c_ids:
                    c_ids = [tokenizer.eos_token_id or 0]
                rew, meta = score_order_completion(env_snap, side, raw, corps_agent, seed=rollout_seed)
                comp_ids_list.append(c_ids)
                rewards.append(rew)
                valid_count += int(meta["valid_format"])

            adv = compute_group_advantages(rewards)

            # 2. Capture frozen-policy reference log-probs for Schulman KL penalty
            ref_lps = [mx.stop_gradient(_seq_completion_logprobs(prompt_ids, c_ids)) for c_ids in comp_ids_list]
            mx.eval(*ref_lps)

            # 3. Single GRPO policy gradient + Continual Learning anchor update
            def loss_fn(m):
                pg_terms = []
                kl_terms = []
                for i, c_ids in enumerate(comp_ids_list):
                    cur_lp = _seq_completion_logprobs(prompt_ids, c_ids)
                    ref_lp = ref_lps[i]
                    ratio = mx.exp(mx.clip(cur_lp - ref_lp, -5.0, 5.0))
                    a_i = float(adv[i])
                    pg_terms.append(-mx.mean(ratio * a_i))
                    # Unbiased Schulman KL(ref || cur)
                    log_r = ref_lp - cur_lp
                    kl_terms.append(mx.mean(mx.exp(mx.clip(log_r, -5.0, 5.0)) - log_r - 1.0))

                loss = mx.mean(mx.stack(pg_terms)) + cl_cfg.kl_anchor_coef * mx.mean(mx.stack(kl_terms))
                if cl_cfg.lora_anchor_l2 > 0.0 and stage_idx > 0:
                    l2_terms = []
                    for k, v in tree_flatten(m.trainable_parameters()):
                        if k in anchor_weights:
                            l2_terms.append(mx.mean((v - anchor_weights[k]) ** 2))
                    if l2_terms:
                        loss = loss + cl_cfg.lora_anchor_l2 * mx.mean(mx.stack(l2_terms))
                return loss

            loss_val, grads = nn.value_and_grad(model, loss_fn)(model)
            grads, grad_norm_mx = optim.clip_grad_norm(grads, max_norm=1.0)
            grad_norm = float(grad_norm_mx.item())
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss_val)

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

        # Snapshot LoRA weights as Continual Learning anchor for the next campaign
        anchor_weights = {
            k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())
        }
        mx.eval(*anchor_weights.values())

        # Save stage LoRA adapter
        safe_model = Path(model_id).name.replace("/", "_")
        stage_adapter = output_dir / "adapters" / f"{safe_model}_{method}_stage{stage_idx + 1}"
        save_lora_adapter(model, stage_adapter, lora_layers, lora_cfg)

        # Evaluate across all 4 theaters
        if eval_games > 0:
            row = {}
            for j, ev_th in enumerate(theaters):
                ev = evaluate_staff_on_theater(
                    corps_agent, ev_th, n_games=eval_games, seed=seed + 1000 * (stage_idx + 1) + j, board_shape=board_shape
                )
                win_matrix[stage_idx, j] = ev["win_rate"]
                row[ev_th] = ev["win_rate"]
            print(f"  Eval after {theater}: {row}")
        prior_theaters.append(theater)

    final_adapter = output_dir / "adapters" / f"{Path(model_id).name}_{method}_seed{seed}"
    save_lora_adapter(model, final_adapter, lora_layers, lora_cfg)

    cl_summary = compute_cl_metrics(win_matrix)
    elapsed = round(time.time() - t0, 1)
    report = {
        "model_id": model_id,
        "method": method,
        "board_shape": board_shape,
        "seed": seed,
        "steps_per_theater": steps_per_theater,
        "group_size": group_size,
        "adapter_path": str(final_adapter),
        "theaters": theaters,
        "win_matrix": [[round(float(v), 4) for v in row] for row in win_matrix],
        "cl_metrics": cl_summary,
        "elapsed_sec": elapsed,
        "history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    out_json = output_dir / f"llm_run_{method}_seed{seed}.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nMLX-GRPO Complete ({elapsed}s) | adapter={final_adapter} | CL={json.dumps(cl_summary)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MLX LoRA + GRPO Continual RL for Qwen3 General Staff.")
    parser.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    parser.add_argument("--method", choices=list(LLM_CL_METHODS), default="kl_anchored_grpo")
    parser.add_argument(
        "--corps-checkpoint",
        type=Path,
        default=Path("results/checkpoints/doctrine_conditioned_ppo_seed42.pt"),
    )
    parser.add_argument("--steps-per-theater", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--eval-games", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-layers", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--board-shape", choices=[*BOARD_SHAPE_ORDER, "random"], default=DEFAULT_BOARD_SHAPE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/llm"))
    args = parser.parse_args()

    run_llm_continual_grpo(
        model_id=args.model,
        method=args.method,
        corps_checkpoint=args.corps_checkpoint,
        steps_per_theater=args.steps_per_theater,
        group_size=args.group_size,
        eval_games=args.eval_games,
        lora_rank=args.lora_rank,
        lora_layers=args.lora_layers,
        lr=args.lr,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        board_shape=args.board_shape,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
