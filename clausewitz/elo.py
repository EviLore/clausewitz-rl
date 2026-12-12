"""Automated Round-Robin Bradley-Terry Elo Tournament across bots, CL checkpoints, and LLM/VLM Staff.

Usage:
    .venv/bin/python -m clausewitz.elo --games-per-pair 8 --board-shape random
    .venv/bin/python -m clausewitz.elo --games-per-pair 8 --include-llm --include-vlm --llm-games-per-pair 8
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from clausewitz.benchmark import METHOD_LABELS
from clausewitz.doctrine import THEATER_ORDER
from clausewitz.game import WargameEnv
from clausewitz.maps import BOARD_SHAPE_ORDER
from clausewitz.opponents import RandomBot, TacticalBot
from clausewitz.replay import PolicyAgent


@dataclass
class Competitor:
    cid: str
    label: str
    kind: str  # "heuristic" | "checkpoint" | "llm" | "vlm"
    make_agent: Callable[[int], object]


def fit_bradley_terry_elo(
    ids: list[str],
    results: list[tuple[str, str, float]],
    anchor_id: str | None = "tactical",
    anchor_elo: float = 1000.0,
    l2_reg: float = 1e-2,
    n_iters: int = 400,
) -> dict[str, float]:
    """Fit order-independent Elo ratings via L2-regularized Bradley-Terry MLE.

    ``results`` is a list of ``(id_a, id_b, score_a)`` where ``score_a`` in ``{1.0, 0.5, 0.0}``.
    """
    n = len(ids)
    idx = {cid: i for i, cid in enumerate(ids)}
    s = np.zeros(n, dtype=np.float64)  # natural log-strength; Elo = anchor + 400/ln(10) * (s - s_anchor)
    scale = 400.0 / math.log(10.0)

    # Aggregate pairwise wins and counts
    w = np.zeros((n, n), dtype=np.float64)
    m = np.zeros((n, n), dtype=np.float64)
    for a, b, score_a in results:
        ia, ib = idx[a], idx[b]
        w[ia, ib] += float(score_a)
        w[ib, ia] += 1.0 - float(score_a)
        m[ia, ib] += 1.0
        m[ib, ia] += 1.0

    # Damped Newton / gradient ascent on concave regularized log-likelihood
    for _ in range(n_iters):
        diff = s[:, None] - s[None, :]
        p = 1.0 / (1.0 + np.exp(-np.clip(diff, -20.0, 20.0)))
        grad = (w - m * p).sum(axis=1) - l2_reg * s
        hess_diag = (m * p * (1.0 - p)).sum(axis=1) + l2_reg + 1e-6
        step = np.clip(grad / hess_diag, -0.5, 0.5)
        s += 0.5 * step
        s -= s.mean()
        if np.max(np.abs(step)) < 1e-6:
            break

    shift = s[idx[anchor_id]] if anchor_id in idx else float(s.mean())
    return {cid: round(float(anchor_elo + scale * (s[idx[cid]] - shift)), 1) for cid in ids}


def play_match(
    agent0: object,
    agent1: object,
    theater: str,
    board_shape: str,
    seed: int,
    max_steps: int = 1200,
) -> float:
    """Return Player 0's match score: ``1.0`` (win), ``0.5`` (draw), or ``0.0`` (loss)."""
    env = WargameEnv(doctrine=theater, seed=seed, board_shape=board_shape, record_history=False)
    steps = 0
    while not env.done and steps < max_steps:
        act = int(agent0.act(env)) if env.current_player == 0 else int(agent1.act(env))
        env.step(act)
        steps += 1
    out = env.outcome(0)
    return 1.0 if out > 0 else (0.5 if out == 0 else 0.0)


def _pretty_ckpt_label(stem: str) -> str:
    if stem.startswith("champion_ppo"):
        return "Champion PPO (FiLM+Replay+League)"
    if stem.startswith("doctrine_conditioned_ppo_league"):
        return "Doctrine-FiLM PPO (League)"
    if stem.startswith("doctrine_conditioned_ppo_10sites"):
        return "Doctrine-FiLM PPO (10-Sites)"
    for method_key, pretty in METHOD_LABELS.items():
        if stem.startswith(method_key):
            return pretty
    return stem


def discover_competitors(
    checkpoints_dir: Path = Path("results/checkpoints"),
    include_llm: bool = False,
    include_vlm: bool = False,
    llm_model: str = "mlx-community/Qwen3-4B-4bit",
    llm_adapter: Path | None = Path("results/llm_4b/adapters/Qwen3-4B-4bit_base_kl_grpo_seed42"),
    vlm_model: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    device: torch.device = torch.device("cpu"),
    seed_filter: str | None = "seed42",
) -> list[Competitor]:
    comps: list[Competitor] = [
        Competitor("random", "RandomBot", "heuristic", lambda s: RandomBot(seed=s)),
        Competitor("tactical", "TacticalBot", "heuristic", lambda s: TacticalBot(aggression=1.0, noise=0.10, seed=s)),
    ]

    ckpt_cache: dict[Path, PolicyAgent] = {}
    if checkpoints_dir.exists():
        for path in sorted(checkpoints_dir.glob("*.pt")):
            if seed_filter and not path.stem.endswith(seed_filter):
                continue
            def _make_ckpt(p: Path) -> Callable[[int], object]:
                def _fn(seed: int) -> object:
                    if p not in ckpt_cache:
                        ckpt_cache[p] = PolicyAgent(p, device=device, deterministic=False)
                    ckpt_cache[p].generator = torch.Generator().manual_seed(seed)
                    return ckpt_cache[p]
                return _fn
            comps.append(Competitor(f"ckpt:{path.stem}", _pretty_ckpt_label(path.stem), "checkpoint", _make_ckpt(path)))

    corps_ckpt = checkpoints_dir / "champion_ppo_seed42.pt"
    if not corps_ckpt.exists():
        corps_ckpt = checkpoints_dir / "doctrine_conditioned_ppo_seed42.pt"
    if not corps_ckpt.exists():
        corps_ckpt = checkpoints_dir / "doctrine_conditioned_ppo_league_seed42.pt"

    if include_llm and corps_ckpt.exists():
        from clausewitz.llm.commander import HierarchicalStaffAgent, MLXStaffBackend

        adapter = llm_adapter if (llm_adapter and llm_adapter.exists()) else None
        backend_box: list[object] = []

        def _make_llm(seed: int) -> object:
            if not backend_box:
                backend_box.append(MLXStaffBackend(model_id=llm_model, adapter_path=adapter))
            return HierarchicalStaffAgent(
                backend=backend_box[0],
                temperature=0.0,
                corps_checkpoint=corps_ckpt,
                deterministic_corps=False,
                seed=seed,
            )

        lbl = f"Qwen3-4B GRPO ({'Base-KL' if adapter else 'Base'})"
        comps.append(Competitor("llm:qwen3_4b_grpo", lbl, "llm", _make_llm))

    if include_vlm and corps_ckpt.exists():
        from clausewitz.llm.vision import MLXVLMStaffBackend, VisionStaffAgent

        vlm_box: list[object] = []

        def _make_vlm(seed: int) -> object:
            if not vlm_box:
                vlm_box.append(MLXVLMStaffBackend(model_id=vlm_model, use_vision=True))
            return VisionStaffAgent(
                backend=vlm_box[0],
                temperature=0.0,
                corps_checkpoint=corps_ckpt,
                deterministic_corps=False,
                use_vision=True,
                seed=seed,
            )

        comps.append(Competitor("vlm:qwen35_4b_vision", "Qwen3.5-4B Vision VLM", "vlm", _make_vlm))

    return comps


def run_tournament(
    competitors: list[Competitor],
    games_per_pair: int = 8,
    llm_games_per_pair: int = 8,
    board_shape: str = "random",
    seed: int = 42,
    output_json: Path = Path("results/elo_leaderboard.json"),
    figure_path: Path | None = Path("docs/figures/elo_leaderboard.png"),
) -> dict:
    """Run a balanced round-robin tournament and compute Bradley-Terry Elo ratings."""
    t0 = time.time()
    if any(n < 2 or n % 2 for n in (games_per_pair, llm_games_per_pair)):
        raise ValueError("Tournament counts must be positive even numbers for side swaps")
    rng = np.random.default_rng(seed)
    worlds = rng.integers(1 << 30, size=max(games_per_pair, llm_games_per_pair) // 2)
    games = []
    ids = [c.cid for c in competitors]
    theaters = list(THEATER_ORDER)

    results: list[tuple[str, str, float]] = []
    wins = {cid: 0 for cid in ids}
    draws = {cid: 0 for cid in ids}
    losses = {cid: 0 for cid in ids}
    pair_scores: dict[tuple[str, str], list[float]] = {}

    n = len(competitors)
    total_pairs = n * (n - 1) // 2
    pair_idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            pair_idx += 1
            ca, cb = competitors[i], competitors[j]
            is_slow = ca.kind in ("llm", "vlm") or cb.kind in ("llm", "vlm")
            n_g = llm_games_per_pair if is_slow else games_per_pair
            scores_a: list[float] = []
            for g in range(n_g):
                th = theaters[(g // 2) % len(theaters)]
                g_seed = int(worlds[g // 2])
                a_agent = ca.make_agent(g_seed + 11)
                b_agent = cb.make_agent(g_seed + 22)
                if g % 2 == 0:
                    sc_a = play_match(a_agent, b_agent, theater=th, board_shape=board_shape, seed=g_seed)
                else:
                    sc_b = play_match(b_agent, a_agent, theater=th, board_shape=board_shape, seed=g_seed)
                    sc_a = 1.0 - sc_b
                scores_a.append(sc_a)
                games.append({"a": ca.cid, "b": cb.cid, "a_side": g % 2,
                              "theater": th, "seed": g_seed, "score_a": sc_a})
                results.append((ca.cid, cb.cid, sc_a))
                if sc_a > 0.75:
                    wins[ca.cid] += 1
                    losses[cb.cid] += 1
                elif sc_a < 0.25:
                    losses[ca.cid] += 1
                    wins[cb.cid] += 1
                else:
                    draws[ca.cid] += 1
                    draws[cb.cid] += 1
            pair_scores[(ca.cid, cb.cid)] = scores_a
            mean_a = float(np.mean(scores_a))
            print(f"[{pair_idx:2d}/{total_pairs}] {ca.label:28s} vs {cb.label:28s} -> {mean_a:.3f} ({n_g}g)")

    elos = fit_bradley_terry_elo(ids, results, anchor_id="tactical", anchor_elo=1000.0)
    entries = []
    for c in competitors:
        g_tot = wins[c.cid] + draws[c.cid] + losses[c.cid]
        wr = (wins[c.cid] + 0.5 * draws[c.cid]) / max(g_tot, 1)
        entries.append({
            "id": c.cid,
            "label": c.label,
            "kind": c.kind,
            "elo": elos[c.cid],
            "win_rate": round(wr, 4),
            "wins": wins[c.cid],
            "draws": draws[c.cid],
            "losses": losses[c.cid],
            "games": g_tot,
        })
    entries.sort(key=lambda e: e["elo"], reverse=True)

    ordered_ids = [e["id"] for e in entries]
    n_ord = len(ordered_ids)
    matrix = [[None for _ in range(n_ord)] for _ in range(n_ord)]
    for r_i, ida in enumerate(ordered_ids):
        for c_i, idb in enumerate(ordered_ids):
            if r_i == c_i:
                continue
            if (ida, idb) in pair_scores:
                matrix[r_i][c_i] = round(float(np.mean(pair_scores[(ida, idb)])), 3)
            elif (idb, ida) in pair_scores:
                matrix[r_i][c_i] = round(1.0 - float(np.mean(pair_scores[(idb, ida)])), 3)

    report = {
        "seed": seed,
        "games": games,
        "board_shape": board_shape,
        "games_per_pair": games_per_pair,
        "llm_games_per_pair": llm_games_per_pair,
        "total_games": len(results),
        "anchor": "TacticalBot = 1000 Elo",
        "elapsed_sec": round(time.time() - t0, 1),
        "leaderboard": entries,
        "pairwise_matrix": matrix,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2))
    print(f"\n=== Round-Robin Elo Leaderboard ({len(results)} games, {report['elapsed_sec']}s) ===")
    for rank, e in enumerate(entries, 1):
        print(f"  #{rank} {e['label']:28s} | Elo {e['elo']:6.1f} | WR {e['win_rate']*100:5.1f}% ({e['wins']}W-{e['draws']}D-{e['losses']}L)")

    if figure_path is not None:
        _plot_elo_leaderboard(report, figure_path)
    return report


def _plot_elo_leaderboard(report: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = report["leaderboard"]
    labels = [e["label"] for e in entries][::-1]
    elos = [e["elo"] for e in entries][::-1]
    colors = [
        "#10b981" if e["kind"] == "vlm"
        else "#a78bfa" if e["kind"] == "llm"
        else "#38bdf8" if e["kind"] == "checkpoint"
        else "#94a3b8"
        for e in entries
    ][::-1]

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.55 * len(entries) + 1.4)), dpi=160)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0f172a")
    bars = ax.barh(labels, elos, color=colors, edgecolor="#1e293b", height=0.64)
    ax.axvline(1000.0, color="#f59e0b", linestyle="--", linewidth=1.2, alpha=0.85, label="TacticalBot Anchor (1000 Elo)")
    for bar, e in zip(bars, entries[::-1]):
        ax.text(
            bar.get_width() + 10,
            bar.get_y() + bar.get_height() / 2,
            f"{e['elo']:.0f} ({e['win_rate']*100:.1f}%)",
            va="center",
            ha="left",
            color="#f1f5f9",
            fontsize=8.5,
            fontweight="bold",
            family="monospace",
        )
    ax.set_xlabel("Bradley-Terry Elo Rating (TacticalBot = 1000)", color="#cbd5e1", fontsize=9.5)
    ax.set_title(
        f"clausewitz-rl Round-Robin Elo Leaderboard ({report['total_games']} games · {report['board_shape']} sites)",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    ax.set_xlim(min(elos) - 60, max(elos) + 165)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Round-Robin Bradley-Terry Elo Tournament.")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("results/checkpoints"))
    parser.add_argument("--games-per-pair", type=int, default=8)
    parser.add_argument("--llm-games-per-pair", type=int, default=8)
    parser.add_argument("--board-shape", choices=[*BOARD_SHAPE_ORDER, "random"], default="random")
    parser.add_argument("--include-llm", action="store_true")
    parser.add_argument("--include-vlm", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=Path("results/elo_leaderboard.json"))
    parser.add_argument("--figure-path", type=Path, default=Path("docs/figures/elo_leaderboard.png"))
    args = parser.parse_args()

    comps = discover_competitors(
        checkpoints_dir=args.checkpoints_dir,
        include_llm=args.include_llm,
        include_vlm=args.include_vlm,
    )
    run_tournament(
        competitors=comps,
        games_per_pair=args.games_per_pair,
        llm_games_per_pair=args.llm_games_per_pair,
        board_shape=args.board_shape,
        seed=args.seed,
        output_json=args.output_json,
        figure_path=args.figure_path,
    )


if __name__ == "__main__":
    main()
