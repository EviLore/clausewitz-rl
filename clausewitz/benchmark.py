"""Multi-seed 5-method Continual RL benchmark runner and publication figure generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from clausewitz.cl.methods import CL_METHODS
from clausewitz.doctrine import THEATER_ORDER
from clausewitz.train import run_continual_experiment

METHOD_LABELS: dict[str, str] = {
    "naive_ppo": "Naive PPO",
    "replay_ppo": "Replay PPO",
    "ewc_kl_ppo": "EWC + KL PPO",
    "cbp_ppo": "CBP / S&P PPO",
    "doctrine_conditioned_ppo": "Doctrine-FiLM PPO",
}

METHOD_COLORS: dict[str, str] = {
    "naive_ppo": "#94a3b8",
    "replay_ppo": "#38bdf8",
    "ewc_kl_ppo": "#f59e0b",
    "cbp_ppo": "#a855f7",
    "doctrine_conditioned_ppo": "#10b981",
}

THEATER_SHORT: dict[str, str] = {
    "schwerpunkt": "1. Schwerpunkt\n(1805 Open)",
    "kleinkrieg": "2. Kleinkrieg\n(Villages)",
    "nebel_vedettes": "3. Nebel\n(Deep Fog)",
    "kulminationspunkt": "4. Kulmination\n(Winter)",
}


def load_reports(
    output_dir: Path,
    methods: list[str] | None = None,
    seeds: list[int] | None = None,
    expected_config: dict | None = None,
) -> dict[str, list[dict]]:
    """Load saved ``run_<method>_seed<seed>.json`` reports strictly filtered by method, seed, and config."""
    allowed_seeds = set(int(s) for s in seeds) if seeds is not None else None
    by_method: dict[str, list[dict]] = {}
    for path in sorted(output_dir.glob("run_*_seed*.json")):
        data = json.loads(path.read_text())
        m = data.get("method")
        if not m:
            continue
        seed_val = data.get("seed")
        expected_name = f"run_{m}_seed{seed_val}.json"
        if path.name != expected_name:
            continue
        if methods is not None and m not in methods:
            continue
        if allowed_seeds is not None and int(seed_val) not in allowed_seeds:
            continue
        if expected_config is not None:
            cfg = data.get("config", {})
            for k, v in expected_config.items():
                if k in cfg and cfg[k] != v:
                    raise ValueError(
                        f"Config mismatch in {path}: field {k!r} is {cfg[k]!r}, expected {v!r}"
                    )
        by_method.setdefault(m, []).append(data)
    # Preserve canonical CL_METHODS ordering
    ordered: dict[str, list[dict]] = {}
    for m in (methods or list(CL_METHODS)):
        if m in by_method:
            ordered[m] = sorted(by_method[m], key=lambda r: int(r.get("seed", 0)))
    return ordered


def aggregate_reports(reports_by_method: dict[str, list[dict]]) -> dict:
    """Compute mean and std across seeds for matrices, CL metrics, and plasticity curves."""
    metric_keys = [
        "final_avg_win_rate",
        "immediate_avg_win_rate",
        "backward_transfer",
        "mean_forgetting",
        "forward_transfer",
    ]
    summary: dict[str, dict] = {}
    for method, runs in reports_by_method.items():
        if not runs:
            continue
        mats = np.asarray([r["win_matrix"] for r in runs], dtype=np.float64)
        metrics_agg: dict[str, dict[str, float]] = {}
        for k in metric_keys:
            vals = np.asarray([r["cl_metrics"][k] for r in runs], dtype=np.float64)
            metrics_agg[k] = {
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std(ddof=0)), 4),
            }

        n_stages = len(THEATER_ORDER)
        dormant_mat = np.zeros((len(runs), n_stages), dtype=np.float64)
        rank_mat = np.zeros((len(runs), n_stages), dtype=np.float64)
        for i, r in enumerate(runs):
            for rec in r.get("plasticity", []):
                s = int(rec["stage"])
                if 0 <= s < n_stages:
                    dormant_mat[i, s] = float(rec.get("dormant_neuron_ratio", 0.0))
                    rank_mat[i, s] = float(rec.get("effective_rank", 0.0))

        summary[method] = {
            "label": METHOD_LABELS.get(method, method),
            "n_seeds": len(runs),
            "seeds": [int(r["seed"]) for r in runs],
            "mean_elapsed_sec": round(float(np.mean([r.get("elapsed_sec", 0.0) for r in runs])), 1),
            "win_matrix_mean": np.round(mats.mean(axis=0), 4).tolist(),
            "win_matrix_std": np.round(mats.std(axis=0, ddof=0), 4).tolist(),
            "cl_metrics": metrics_agg,
            "plasticity": {
                "dormant_mean": np.round(dormant_mat.mean(axis=0), 4).tolist(),
                "dormant_std": np.round(dormant_mat.std(axis=0, ddof=0), 4).tolist(),
                "effective_rank_mean": np.round(rank_mat.mean(axis=0), 2).tolist(),
                "effective_rank_std": np.round(rank_mat.std(axis=0, ddof=0), 2).tolist(),
            },
        }
    return {
        "theaters": list(THEATER_ORDER),
        "methods": summary,
    }


def _smooth(arr: np.ndarray, window: int = 5) -> np.ndarray:
    if len(arr) < window or window <= 1:
        return arr
    kernel = np.ones(window, dtype=np.float64) / window
    pad = window // 2
    padded = np.pad(arr, (pad, window - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def generate_figures(
    reports_by_method: dict[str, list[dict]],
    summary: dict,
    figures_dir: Path,
) -> list[Path]:
    """Render 4x4 heatmaps, CL metric comparison bars, and plasticity/learning curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    methods = [m for m in summary["methods"] if reports_by_method.get(m)]
    if not methods:
        return []

    theaters = summary["theaters"]
    short_labels = [THEATER_SHORT.get(t, t) for t in theaters]
    written: list[Path] = []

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

    # 1. 4x4 Campaign Win-Rate Heatmaps
    n_m = len(methods)
    fig, axes = plt.subplots(1, n_m, figsize=(3.9 * n_m + 0.8, 4.4), squeeze=False)
    im = None
    for idx, m in enumerate(methods):
        ax = axes[0, idx]
        ms = summary["methods"][m]
        mat = np.asarray(ms["win_matrix_mean"], dtype=np.float64)
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="equal")
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                txt_color = "#0f172a" if val > 0.62 else "#f8fafc"
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
        cm = ms["cl_metrics"]
        ax.set_title(
            f"{ms['label']}\nFinal {cm['final_avg_win_rate']['mean']:.2f} | "
            f"BWT {cm['backward_transfer']['mean']:+.2f}",
            fontsize=10.5,
            pad=10,
        )
        ax.set_xticks(range(len(theaters)))
        ax.set_xticklabels([f"C{i+1}" for i in range(len(theaters))])
        ax.set_xlabel("Evaluated Campaign")
        ax.set_yticks(range(len(theaters)))
        if idx == 0:
            ax.set_yticklabels([f"After C{i+1}" for i in range(len(theaters))])
            ax.set_ylabel("Training Stage")
        else:
            ax.set_yticklabels([])

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
        cbar.set_label("Win Rate vs. TacticalBot")
    fig.suptitle("clausewitz-rl — 4×4 Continual Learning Campaign Win-Rate Matrices", fontsize=13, fontweight="bold", y=1.02)
    out1 = figures_dir / "win_rate_matrices.png"
    fig.savefig(out1, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    written.append(out1)

    # 2. Continual Learning Metrics Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(n_m)
    labels = [summary["methods"][m]["label"] for m in methods]
    colors = [METHOD_COLORS.get(m, "#60a5fa") for m in methods]

    width = 0.36
    final_m = [summary["methods"][m]["cl_metrics"]["final_avg_win_rate"]["mean"] for m in methods]
    final_s = [summary["methods"][m]["cl_metrics"]["final_avg_win_rate"]["std"] for m in methods]
    imm_m = [summary["methods"][m]["cl_metrics"]["immediate_avg_win_rate"]["mean"] for m in methods]
    imm_s = [summary["methods"][m]["cl_metrics"]["immediate_avg_win_rate"]["std"] for m in methods]

    ax1.bar(x - width / 2, imm_m, width, yerr=imm_s, capsize=3, label="Immediate (Diagonal)", color="#64748b", alpha=0.85)
    ax1.bar(x + width / 2, final_m, width, yerr=final_s, capsize=3, label="Final Avg (After C4)", color=colors, edgecolor="#f8fafc", linewidth=0.6)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right")
    ax1.set_ylabel("Win Rate")
    ax1.set_title("Campaign Mastery: Immediate vs. Final Retention")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left")

    bwt_m = [summary["methods"][m]["cl_metrics"]["backward_transfer"]["mean"] for m in methods]
    bwt_s = [summary["methods"][m]["cl_metrics"]["backward_transfer"]["std"] for m in methods]
    forg_m = [summary["methods"][m]["cl_metrics"]["mean_forgetting"]["mean"] for m in methods]
    forg_s = [summary["methods"][m]["cl_metrics"]["mean_forgetting"]["std"] for m in methods]
    fwt_m = [summary["methods"][m]["cl_metrics"]["forward_transfer"]["mean"] for m in methods]
    fwt_s = [summary["methods"][m]["cl_metrics"]["forward_transfer"]["std"] for m in methods]

    w3 = 0.25
    ax2.bar(x - w3, bwt_m, w3, yerr=bwt_s, capsize=3, label="Backward Transfer (↑)", color="#38bdf8")
    ax2.bar(x, forg_m, w3, yerr=forg_s, capsize=3, label="Mean Forgetting (↓)", color="#f43f5e")
    ax2.bar(x + w3, fwt_m, w3, yerr=fwt_s, capsize=3, label="Forward Transfer (↑)", color="#10b981")
    ax2.axhline(0.0, color="#94a3b8", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=16, ha="right")
    ax2.set_ylabel("Win-Rate Delta")
    ax2.set_title("Transfer & Catastrophic Forgetting Metrics")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(frameon=False, loc="best")

    fig.suptitle("clausewitz-rl — Continual RL Benchmark Comparison", fontsize=13, fontweight="bold", y=1.01)
    out2 = figures_dir / "cl_metrics_comparison.png"
    fig.savefig(out2, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    written.append(out2)

    # 3. Learning Curves + Plasticity (ReDo Dormant Ratio & Effective Rank)
    fig, (ax_l, ax_d, ax_r) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    stages = np.arange(len(theaters))

    for m in methods:
        runs = reports_by_method[m]
        ms = summary["methods"][m]
        color = METHOD_COLORS.get(m, "#60a5fa")
        label = ms["label"]

        # Learning curve (mean rollout win rate over updates)
        min_len = min((len(r.get("history", [])) for r in runs), default=0)
        if min_len > 0:
            curves = np.asarray(
                [[h["rollout_wr"] for h in r["history"][:min_len]] for r in runs],
                dtype=np.float64,
            )
            xs = np.arange(1, min_len + 1)
            mu = _smooth(curves.mean(axis=0), window=min(5, min_len))
            sd = _smooth(curves.std(axis=0, ddof=0), window=min(5, min_len))
            ax_l.plot(xs, mu, color=color, linewidth=2.0, label=label)
            if len(runs) > 1:
                ax_l.fill_between(xs, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.14)

        # Dormant neuron ratio & effective rank across stages
        dm = np.asarray(ms["plasticity"]["dormant_mean"])
        ds = np.asarray(ms["plasticity"]["dormant_std"])
        rm = np.asarray(ms["plasticity"]["effective_rank_mean"])
        rs = np.asarray(ms["plasticity"]["effective_rank_std"])

        ax_d.plot(stages, dm, marker="o", color=color, linewidth=2.0, label=label)
        if len(runs) > 1:
            ax_d.fill_between(stages, np.clip(dm - ds, 0, 1), np.clip(dm + ds, 0, 1), color=color, alpha=0.15)
        ax_r.plot(stages, rm, marker="s", color=color, linewidth=2.0, label=label)
        if len(runs) > 1:
            ax_r.fill_between(stages, np.maximum(rm - rs, 0), rm + rs, color=color, alpha=0.15)

    # Mark campaign boundaries on learning curve
    sample_run = reports_by_method[methods[0]][0]
    upt = int(sample_run.get("updates_per_theater", 0))
    if upt > 0:
        for b in range(1, len(theaters)):
            ax_l.axvline(b * upt + 0.5, color="#64748b", linestyle=":", linewidth=1.1)

    ax_l.set_title("Sequential Rollout Win Rate")
    ax_l.set_xlabel("PPO Update")
    ax_l.set_ylabel("Rollout Win Rate")
    ax_l.set_ylim(-0.02, 1.02)
    ax_l.grid(True, linestyle="--", alpha=0.35)
    ax_l.legend(frameon=False, fontsize=8.5)

    ax_d.set_title("Dormant Neuron Ratio (ReDo ↓)")
    ax_d.set_xticks(stages)
    ax_d.set_xticklabels(short_labels, fontsize=8)
    ax_d.set_ylabel("Dormant Fraction")
    ax_d.grid(True, linestyle="--", alpha=0.35)

    ax_r.set_title("Representation Effective Rank (srank ↑)")
    ax_r.set_xticks(stages)
    ax_r.set_xticklabels(short_labels, fontsize=8)
    ax_r.set_ylabel("Effective Rank")
    ax_r.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("clausewitz-rl — Sequential Learning & Neural Plasticity Dynamics", fontsize=13, fontweight="bold", y=1.02)
    out3 = figures_dir / "plasticity_and_learning.png"
    fig.savefig(out3, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    written.append(out3)

    return written


def run_benchmark(
    methods: list[str],
    seeds: list[int],
    updates_per_theater: int = 60,
    rollout_steps: int = 2048,
    num_envs: int = 32,
    minibatch_size: int = 256,
    lr: float = 5e-4,
    shaping_coef: float = 1.0,
    ent_coef: float = 0.01,
    eval_games: int = 20,
    d_model: int = 96,
    device_str: str = "auto",
    opponent: str = "tactical",
    output_dir: Path = Path("results"),
    overwrite: bool = False,
    plot_only: bool = False,
) -> dict:
    """Run all requested CRL methods across seeds, aggregate metrics, and render plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    expected_cfg = dict(
        updates_per_theater=updates_per_theater,
        rollout_steps=rollout_steps,
        eval_games=eval_games,
        d_model=d_model,
        opponent=opponent,
    )
    if not plot_only:
        for method in methods:
            for seed in seeds:
                out_json = output_dir / f"run_{method}_seed{seed}.json"
                if out_json.exists() and not overwrite:
                    existing = json.loads(out_json.read_text()).get("config", {})
                    for k, v in expected_cfg.items():
                        if k in existing and existing[k] != v:
                            raise ValueError(
                                f"Existing {out_json} has config {k}={existing[k]!r}, expected {v!r} "
                                "(pass --overwrite to replace)"
                            )
                    print(f"[skip] {out_json} already exists (pass --overwrite to re-run)")
                    continue
                run_continual_experiment(
                    method=method,
                    updates_per_theater=updates_per_theater,
                    rollout_steps=rollout_steps,
                    num_envs=num_envs,
                    minibatch_size=minibatch_size,
                    lr=lr,
                    shaping_coef=shaping_coef,
                    ent_coef=ent_coef,
                    eval_games=eval_games,
                    d_model=d_model,
                    seed=seed,
                    device_str=device_str,
                    opponent=opponent,
                    output_dir=output_dir,
                )

    reports = load_reports(output_dir, methods=methods, seeds=seeds, expected_config=expected_cfg)
    summary = aggregate_reports(reports)
    summary_path = output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote aggregated summary to {summary_path}")

    figs = generate_figures(reports, summary, output_dir / "figures")
    for f in figs:
        print(f"Wrote figure {f}")

    # Compact leaderboard printout
    print("\n=== Continual RL Benchmark Leaderboard ===")
    print(f"{'Method':<22} | {'Seeds':>5} | {'Final WR':>11} | {'Immed WR':>11} | {'BWT':>11} | {'Forget':>11} | {'FWT':>11}")
    print("-" * 97)
    for m, ms in summary["methods"].items():
        cm = ms["cl_metrics"]
        print(
            f"{ms['label']:<22} | {ms['n_seeds']:5d} | "
            f"{cm['final_avg_win_rate']['mean']:.3f}±{cm['final_avg_win_rate']['std']:.3f} | "
            f"{cm['immediate_avg_win_rate']['mean']:.3f}±{cm['immediate_avg_win_rate']['std']:.3f} | "
            f"{cm['backward_transfer']['mean']:+.3f}±{cm['backward_transfer']['std']:.3f} | "
            f"{cm['mean_forgetting']['mean']:.3f}±{cm['mean_forgetting']['std']:.3f} | "
            f"{cm['forward_transfer']['mean']:+.3f}±{cm['forward_transfer']['std']:.3f}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-method Continual RL benchmark and generate plots.")
    parser.add_argument("--methods", nargs="+", choices=list(CL_METHODS), default=list(CL_METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--updates-per-theater", type=int, default=60)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--shaping-coef", type=float, default=1.0)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--opponent", choices=["tactical", "random"], default="tactical")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    run_benchmark(
        methods=args.methods,
        seeds=args.seeds,
        updates_per_theater=args.updates_per_theater,
        rollout_steps=args.rollout_steps,
        num_envs=args.num_envs,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        shaping_coef=args.shaping_coef,
        ent_coef=args.ent_coef,
        eval_games=args.eval_games,
        d_model=args.d_model,
        device_str=args.device,
        opponent=args.opponent,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        plot_only=args.plot_only,
    )


if __name__ == "__main__":
    main()
