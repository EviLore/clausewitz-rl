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
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from clausewitz.cl.metrics import compute_cl_metrics
from clausewitz.doctrine import THEATER_ORDER
from clausewitz.game import WargameEnv
from clausewitz.llm.commander import HierarchicalStaffAgent, MLXStaffBackend
from clausewitz.llm.evaluation import checkpoint_info, evaluate_staff_on_theater, runtime_versions
from clausewitz.llm.prompting import SYSTEM_PROMPT, parse_operational_order, serialize_staff_briefing
from clausewitz.maps import BOARD_SHAPE_ORDER, DEFAULT_BOARD_SHAPE
from clausewitz.opponents import TacticalBot


@dataclass(frozen=True)
class LLMCLConfig:
    name: str
    replay_prob: float = 0.0
    kl_anchor_coef: float = 0.02      # Schulman KL penalty vs prior-stage adapter
    base_kl_coef: float = 0.0         # Schulman KL penalty vs frozen pretrained base model
    lora_anchor_l2: float = 0.0       # quadratic L2 consolidation toward prior-stage LoRA weights


LLM_CL_METHODS: dict[str, LLMCLConfig] = {
    "naive_grpo": LLMCLConfig(name="naive_grpo", replay_prob=0.0, kl_anchor_coef=0.0, base_kl_coef=0.0, lora_anchor_l2=0.0),
    "replay_grpo": LLMCLConfig(name="replay_grpo", replay_prob=0.30, kl_anchor_coef=0.02, base_kl_coef=0.0, lora_anchor_l2=0.0),
    "kl_anchored_grpo": LLMCLConfig(
        name="kl_anchored_grpo",
        replay_prob=0.25,
        kl_anchor_coef=0.05,
        base_kl_coef=0.0,
        lora_anchor_l2=0.02,
    ),
    "base_kl_grpo": LLMCLConfig(
        name="base_kl_grpo",
        replay_prob=0.25,
        kl_anchor_coef=0.06,
        base_kl_coef=0.08,
        lora_anchor_l2=0.02,
    ),
    "outcome_base_kl_grpo": LLMCLConfig(
        name="outcome_base_kl_grpo",
        replay_prob=0.30,
        kl_anchor_coef=0.06,
        base_kl_coef=0.10,
        lora_anchor_l2=0.02,
    ),
    "grounded_vlm_grpo": LLMCLConfig(
        name="grounded_vlm_grpo",
        replay_prob=0.35,
        kl_anchor_coef=0.10,
        base_kl_coef=0.25,
        lora_anchor_l2=0.05,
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
    corps_agent = corps_agent.for_episode(int(rng.integers(1 << 30)))
    corps_agent.bias_strength = 0.0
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
    n_rollouts: int = 1,
) -> tuple[float, dict]:
    """Roll out a candidate General Staff completion in cloned env(s) for verifiable reward.

    Set ``lookahead_turns <= 0`` for full-episode campaign outcome rollouts.
    """
    order = parse_operational_order(raw_completion)
    if not order.valid_format:
        # Strict format gate: malformed completions never outrank valid tactical orders under GRPO
        return -1.50, {
            "valid_format": False,
            "posture": order.posture,
            "sector": order.sector,
            "priority": order.priority,
            "delta_pot": 0.0,
            "terminal": 0.0,
        }

    if n_rollouts < 1:
        raise ValueError("n_rollouts must be positive")
    delta_pots: list[float] = []
    terms: list[float] = []
    for r_idx in range(n_rollouts):
        sim = copy.deepcopy(env)
        r_seed = seed + r_idx * 97
        sim.rng = np.random.default_rng(r_seed)
        opp = TacticalBot(aggression=1.0, noise=0.12, seed=r_seed + 7)
        player = corps_agent.for_episode(r_seed + 11)
        start_pot = sim.potential(side)
        start_turn = sim.turn

        # Staff decides once per friendly turn. Later turns use the unguided executor.
        while not sim.done:
            if sim.current_player == side and sim.turn != start_turn:
                if lookahead_turns > 0 and sim.turn - start_turn >= lookahead_turns:
                    break
                player.bias_strength = 0.0
            if sim.current_player == side:
                sim.step(player.act_with_order(sim, order))
            else:
                sim.step(opp.act(sim))

        delta_pots.append(float(sim.potential(side) - start_pot))
        terms.append(float(sim.outcome(side)) if sim.done else 0.0)

    mean_dp = float(np.mean(delta_pots))
    mean_term = float(np.mean(terms))
    # Keep full-game credit interpretable. Use shaping only for short horizons.
    reward = mean_term if lookahead_turns <= 0 else float(np.clip(2.5 * mean_dp + mean_term, -1, 1))
    return reward, {
        "valid_format": order.valid_format,
        "posture": order.posture,
        "sector": order.sector,
        "priority": order.priority,
        "delta_pot": round(mean_dp, 4),
        "terminal": round(mean_term, 4),
        "outcomes": terms,
    }


def compute_group_advantages(rewards: list[float], min_std: float = 0.0) -> np.ndarray:
    """GRPO group-relative advantages; set ``min_std > 0`` to prevent noise amplification."""
    arr = np.asarray(rewards, dtype=np.float32)
    std = float(arr.std())
    if std < 1e-6:
        return np.zeros_like(arr)
    denom = max(std, float(min_std))
    return (arr - float(arr.mean())) / (denom + 1e-6)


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


def score_group(env, side, replies, agent, seed, lookahead_turns, n_rollouts):
    """Share matched scores for duplicate decisions without discarding sample multiplicity."""
    cache = {}
    samples = []
    for raw in replies:
        order = parse_operational_order(raw)
        key = (order.posture, order.sector, order.priority) if order.valid_format else None
        if key not in cache:
            cache[key] = score_order_completion(env, side, raw, agent, seed, lookahead_turns, n_rollouts)
        reward, meta = cache[key]
        samples.append({**meta, "reward": reward})
    return samples, len(cache.keys() - {None})


def train_staff(
    agent, sample_group, cfg: LLMCLConfig, *, model_id: str, output_dir: Path,
    steps_per_theater: int, group_size: int, eval_games: int, board_shape: str,
    lora_cfg: dict, lora_layers: int, lr: float, lookahead_turns: int,
    rollouts_per_completion: int, mode: str | None = None, min_max_reward: float = -1e9,
) -> dict:
    """Identical campaign schedule, RNG isolation and objective for both MLX backends."""
    import mlx.core as mx
    import mlx.optimizers as optim
    from clausewitz.llm.policy_gradient import snapshot, update_group

    seed = agent.seed
    if steps_per_theater < 1:
        raise ValueError("steps_per_theater must be positive")
    model = agent.backend.model
    model.eval()
    base = snapshot(model)
    if not base or any("lora_" not in k for k in base):
        raise ValueError("Expected only LoRA parameters to be trainable")
    mx.eval(base)
    optimizer = optim.AdamW(learning_rate=lr)
    prior = None
    tag = f"{mode}_" if mode else ""
    suffix = f"{tag}{cfg.name}_seed{seed}"
    out_json = output_dir / (("vlm_cl_" if mode else "llm_run_") + suffix + ".json")
    adapters = output_dir / "adapters"
    stem = f"{Path(model_id).name}_{suffix}"
    final_adapter = adapters / stem
    if out_json.exists() or final_adapter.exists():
        raise FileExistsError(f"Run {suffix} already exists. Use a fresh --output-dir.")
    theaters = list(THEATER_ORDER)
    evaluations, history = [], []
    t0 = time.time()

    def evaluate():
        results = {}
        for j, theater in enumerate(theaters):
            results[theater] = evaluate_staff_on_theater(
                agent, theater, eval_games, seed + 900 + j, board_shape
            )
        evaluations.append(results)
        return [results[t]["win_rate"] for t in theaters]

    untrained = evaluate() if eval_games else None
    matrix = []
    for stage, theater in enumerate(theaters):
        for step in range(1, steps_per_theater + 1):
            # Independent streams keep snapshot generation and evaluation from
            # changing later generation seeds, even when a group is rejected.
            schedule, world, generation, rollout = np.random.SeedSequence([seed, stage, step]).spawn(4)
            rng = np.random.default_rng(schedule)
            sampled = theater
            if stage and rng.random() < cfg.replay_prob:
                sampled = theaters[int(rng.integers(stage))]
            gen_seed = int(generation.generate_state(1)[0])
            rollout_seed = int(rollout.generate_state(1)[0])
            env, side = sample_battle_snapshot(sampled, board_shape, np.random.default_rng(world), agent)
            mx.random.seed(gen_seed)
            draws, score = sample_group(env, side)
            samples, distinct = score_group(
                env, side, [raw for raw, _ in draws], agent, rollout_seed,
                lookahead_turns, rollouts_per_completion,
            )
            for sample, (_, trace) in zip(samples, draws, strict=True):
                sample.update(trace)
            if distinct < 2:
                metrics = {"skip": "insufficient_distinct_valid_orders", "grad_norm": 0.0}
            else:
                # Qwen3.5's inference-only gated-delta Metal kernel has no VJP.
                # Score student and references with the differentiable path.
                model.train()
                try:
                    metrics = update_group(
                        model, optimizer, score, samples, cfg, base, prior, agent.max_tokens,
                        min_span=0.10 if mode or cfg.name == "outcome_base_kl_grpo" else 0.0,
                        min_reward=min_max_reward,
                    )
                finally:
                    model.eval()
            rewards = [s["reward"] for s in samples]
            history.append({
                "stage": stage, "theater": theater, "sampled_theater": sampled,
                "step": step, "generation_seed": gen_seed, "rollout_seed": rollout_seed,
                "site": env.layout.board_shape, "side": side, "turn": env.turn,
                "distinct_valid_orders": distinct, "samples": samples,
                "valid_frac": sum(s["valid_format"] for s in samples) / group_size,
                "mean_reward": float(np.mean(rewards)), "max_reward": max(rewards),
                **metrics,
            })
            print(f"{theater} step {step}: {distinct} orders, {metrics}", flush=True)
        prior = snapshot(model)
        mx.eval(prior)
        save_lora_adapter(model, adapters / f"{stem}_stage{stage + 1}", lora_layers, lora_cfg)
        if eval_games:
            matrix.append(evaluate())
            print(f"After {theater}: {matrix[-1]}", flush=True)
    save_lora_adapter(model, final_adapter, lora_layers, lora_cfg)
    report = {
        "model_id": model_id, "method": cfg.name, "board_shape": board_shape,
        "seed": seed, "steps_per_theater": steps_per_theater, "group_size": group_size,
        "adapter_path": str(final_adapter), "theaters": theaters,
        "untrained_win_rates": untrained, "win_matrix": matrix, "evaluations": evaluations,
        "cl_metrics": compute_cl_metrics(matrix, untrained_scores=untrained) if eval_games else None,
        "elapsed_sec": round(time.time() - t0, 1), "history": history,
        "updates": sum(s["skip"] is None for s in history),
        "config": {
            **asdict(cfg), **checkpoint_info(agent.corps_checkpoint),
            "objective": "dr_grpo", "lora": lora_cfg, "layers": lora_layers,
            "lr": lr, "eval_games": eval_games, "eval_temperature": 0.0,
            "temperature": agent.temperature, "top_k": 0, "top_p": 1.0,
            "max_tokens": agent.max_tokens,
            "lookahead_turns": lookahead_turns, "rollouts_per_completion": rollouts_per_completion,
            "min_max_reward": min_max_reward, "versions": runtime_versions(),
        },
    }
    if mode:
        report.update(mode=mode, use_vision=agent.use_vision)
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"Saved {out_json} ({report['updates']} updates)")
    return report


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
    lookahead_turns: int = 2,
    rollouts_per_completion: int = 1,
    board_shape: str = DEFAULT_BOARD_SHAPE,
    seed: int = 42,
    output_dir: Path = Path("results/phase0/llm"),
) -> dict:
    """Run sequential 4-campaign MLX LoRA + GRPO post-training on Apple Silicon."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler
    from clausewitz.llm.policy_gradient import sample_reply, validate_training

    validate_training(temperature, group_size, eval_games, lora_layers, max_tokens, rollouts_per_completion)
    checkpoint_info(corps_checkpoint)
    cfg = LLM_CL_METHODS[method]
    mx.random.seed(seed)
    backend = MLXStaffBackend(model_id=model_id)
    model, tokenizer = backend.model, backend.tokenizer
    lora_cfg = {"rank": int(lora_rank), "scale": float(lora_rank * 2), "dropout": 0.0}
    model.freeze()
    linear_to_lora_layers(model, num_layers=lora_layers, config=lora_cfg)
    agent = HierarchicalStaffAgent(backend=backend, corps_checkpoint=corps_checkpoint,
                                   temperature=temperature, max_tokens=max_tokens, seed=seed)
    sampler = make_sampler(temp=temperature, top_p=1.0, top_k=0)

    def sample_group(env, side):
        prompt = backend.format_prompt(SYSTEM_PROMPT, serialize_staff_briefing(env, side))
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        draws = [
            sample_reply(tokenizer, generate_step(mx.array(ids), model, max_tokens=max_tokens,
                                                   sampler=sampler), temperature)
            for _ in range(group_size)
        ]

        def score(m, i):
            full = mx.array([ids + draws[i][1]["token_ids"]], dtype=mx.int32)
            logits = m(full[:, :-1])[:, len(ids) - 1:, :].astype(mx.float32) / temperature
            return -nn.losses.cross_entropy(logits, full[:, len(ids):], reduction="none")[0]

        return draws, score

    return train_staff(
        agent, sample_group, cfg, model_id=model_id, output_dir=output_dir,
        steps_per_theater=steps_per_theater, group_size=group_size, eval_games=eval_games,
        board_shape=board_shape, lora_cfg=lora_cfg, lora_layers=lora_layers, lr=lr,
        lookahead_turns=lookahead_turns, rollouts_per_completion=rollouts_per_completion,
    )


def plot_llm_benchmark(reports: list[dict], out_path: Path) -> Path:
    """Render side-by-side 4x4 campaign matrices and GRPO reward curves for LLM CL methods."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "font.size": 10,
    })

    labels = {
        "naive_grpo": "Naive LoRA-GRPO",
        "replay_grpo": "Replay LoRA-GRPO",
        "kl_anchored_grpo": "KL+L2 Anchored GRPO",
        "base_kl_grpo": "Base+Prev KL GRPO",
        "outcome_base_kl_grpo": "Outcome Base+Prev KL",
    }
    colors = {
        "naive_grpo": "#94a3b8",
        "replay_grpo": "#38bdf8",
        "kl_anchored_grpo": "#f59e0b",
        "base_kl_grpo": "#10b981",
        "outcome_base_kl_grpo": "#a78bfa",
    }

    n = len(reports)
    fig, axes = plt.subplots(1, n + 1, figsize=(4.3 * (n + 1), 4.4), squeeze=False)
    fig.subplots_adjust(wspace=0.32)
    im = None
    for idx, rep in enumerate(reports):
        ax = axes[0, idx]
        mat = np.asarray(rep["win_matrix"], dtype=np.float64)
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="equal")
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = mat[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", color="#0f172a" if v > 0.62 else "#f8fafc", fontsize=9.5, fontweight="bold")
        cm = rep["cl_metrics"]
        m = rep["method"]
        ax.set_title(
            f"{labels.get(m, m)}\nFinal {cm['final_avg_win_rate']:.2f} | BWT {cm['backward_transfer']:+.2f} | FWT {cm['forward_transfer']:+.2f}",
            fontsize=9.5,
            pad=8,
        )
        ax.set_xticks(range(4))
        ax.set_xticklabels(["C1", "C2", "C3", "C4"])
        ax.set_xlabel("Evaluated Campaign")
        ax.set_yticks(range(4))
        if idx == 0:
            ax.set_yticklabels(["After C1", "After C2", "After C3", "After C4"])
            ax.set_ylabel("Training Stage")
        else:
            ax.set_yticklabels([])

    # Rightmost panel: GRPO step reward curves
    ax_r = axes[0, n]
    for rep in reports:
        m = rep["method"]
        hist = rep.get("history", [])
        if hist:
            xs = np.arange(1, len(hist) + 1)
            ys = np.asarray([h["mean_reward"] for h in hist], dtype=np.float64)
            ax_r.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.8, color=colors.get(m, "#f59e0b"), label=labels.get(m, m))
    ax_r.axhline(0.0, color="#64748b", linewidth=0.9, linestyle="--")
    ax_r.set_title("GRPO Step Mean Reward")
    ax_r.set_xlabel("GRPO Update Step")
    ax_r.set_ylabel("Verifiable Rollout Reward")
    ax_r.grid(True, linestyle="--", alpha=0.35)
    ax_r.legend(frameon=False, fontsize=8.5)

    model_name = Path(reports[0]["model_id"]).name if reports else "Qwen3"
    shape = reports[0].get("board_shape", "austerlitz") if reports else ""
    fig.suptitle(f"clausewitz-rl — Open-Weight {model_name} MLX LoRA-GRPO Continual RL ({shape} battle sites)", fontsize=12.5, fontweight="bold", y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main() -> None:
    import torch
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description="MLX LoRA + GRPO Continual RL for Qwen3 General Staff.")
    parser.add_argument("--model", default="mlx-community/Qwen3-1.7B-4bit")
    parser.add_argument("--method", choices=list(LLM_CL_METHODS), default="kl_anchored_grpo")
    parser.add_argument("--methods", nargs="+", choices=list(LLM_CL_METHODS), default=None, help="Run multiple methods and plot comparison")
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
    parser.add_argument("--lookahead-turns", type=int, default=2, help="Rollout turns per completion (<=0 for full-episode campaign outcome)")
    parser.add_argument("--rollouts-per-completion", type=int, default=1, help="Number of paired rollouts averaged per candidate completion")
    parser.add_argument("--board-shape", choices=[*BOARD_SHAPE_ORDER, "random"], default=DEFAULT_BOARD_SHAPE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase0/llm"))
    args = parser.parse_args()

    method_list = args.methods if args.methods else [args.method]
    reports = []
    for m in method_list:
        rep = run_llm_continual_grpo(
            model_id=args.model,
            method=m,
            corps_checkpoint=args.corps_checkpoint,
            steps_per_theater=args.steps_per_theater,
            group_size=args.group_size,
            eval_games=args.eval_games,
            lora_rank=args.lora_rank,
            lora_layers=args.lora_layers,
            lr=args.lr,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            lookahead_turns=args.lookahead_turns,
            rollouts_per_completion=args.rollouts_per_completion,
            board_shape=args.board_shape,
            seed=args.seed,
            output_dir=args.output_dir,
        )
        reports.append(rep)

    if reports and args.eval_games:
        fig_path = plot_llm_benchmark(reports, args.output_dir / "figures" / "llm_grpo_comparison.png")
        print(f"Wrote LLM Continual RL figure to {fig_path}")
        print("\n=== Open-Weight MLX LoRA-GRPO Continual RL Leaderboard ===")
        print(f"{'Method':<20} | {'Final WR':>8} | {'Immed WR':>8} | {'BWT':>8} | {'Forget':>8} | {'FWT':>8}")
        print("-" * 74)
        for rep in reports:
            cm = rep["cl_metrics"]
            print(
                f"{rep['method']:<20} | {cm['final_avg_win_rate']:8.3f} | "
                f"{cm['immediate_avg_win_rate']:8.3f} | {cm['backward_transfer']:+8.3f} | "
                f"{cm['mean_forgetting']:8.3f} | {cm['forward_transfer']:+8.3f}"
            )


if __name__ == "__main__":
    main()
