"""Vision-Language ablation for Clausewitzian General Staff (e.g. Qwen3.5-4B via mlx-vlm).

Renders any Fog-of-War 12x12 hex battlefield into a crisp labeled PNG tactical map and
evaluates whether visual spatial perception improves operational orders on choke-point
and flanking battle sites (Aspern-Essling Twin Bridges, Friedland Hourglass, Berezina,
Jena-Auerstedt Twin Valleys) compared to text-only briefings.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clausewitz.doctrine import Terrain, UNIT_CODES
from clausewitz.game import WargameEnv
from clausewitz.hexgrid import COLS, N_HEX, ROWS, pixel_center, to_rowcol
from clausewitz.llm.commander import HierarchicalStaffAgent
from clausewitz.llm.prompting import (
    SYSTEM_PROMPT,
    OperationalOrder,
    parse_operational_order,
    serialize_staff_briefing,
)
from clausewitz.maps import BOARD_SHAPES, DEFAULT_BOARD_SHAPE
from clausewitz.opponents import TacticalBot

VISION_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\n\nYou are also given a rendered top-down Fog-of-War tactical hex map of the battlefield "
    "(Blue = South/P0, Red = North/P1, dark blue = impassable river, slate = impassable cliff, "
    "green = woods/cover, violet = ridge heights, gold = HQ/Magazines, dimmed hexes = Fog of War). "
    "Use the visual geometry of rivers, bridges, flanks, and unit clusters in your <think> analysis."
)


def render_tactical_map(
    env: WargameEnv,
    player: int,
    out_path: Path,
    show_fog: bool = True,
    dpi: int = 110,
) -> Path:
    """Render a crisp labeled Fog-of-War hex map PNG for Vision-Language Model inspection."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, RegularPolygon

    shape_spec = BOARD_SHAPES.get(env.layout.board_shape, BOARD_SHAPES[DEFAULT_BOARD_SHAPE])
    vis_map = env.visibility_map(player)
    vis_units = env.visible_units(player)
    sup_own = env.supply_dist[player] >= 0

    terrain_fill = {
        int(Terrain.OPEN): "#101a2c",
        int(Terrain.COVER): "#17372e",
        int(Terrain.RIDGE): "#312740",
        int(Terrain.DEPOT): "#3c2c13",
    }
    terrain_edge = {
        int(Terrain.OPEN): "#233552",
        int(Terrain.COVER): "#266150",
        int(Terrain.RIDGE): "#635180",
        int(Terrain.DEPOT): "#d97706",
    }

    fig, ax = plt.subplots(figsize=(5.6, 5.4), dpi=dpi)
    fig.patch.set_facecolor("#070c17")
    ax.set_facecolor("#070c17")

    hex_size = 1.0
    xs_all, ys_all = [], []

    for i in range(N_HEX):
        t = int(env.terrain[i])
        cx, cy = pixel_center(i, size=hex_size)
        # Flip y so row 0 (North/Red) is at top, row 11 (South/Blue) at bottom
        cy = -cy
        xs_all.append(cx)
        ys_all.append(cy)

        if t == int(Terrain.VOID):
            if shape_spec.obstacle_kind == "river":
                poly = RegularPolygon((cx, cy), numVertices=6, radius=hex_size * 0.96, orientation=0,
                                      facecolor="#082442", edgecolor="#1e4976", linewidth=0.9)
                ax.add_patch(poly)
            elif shape_spec.obstacle_kind == "cliff":
                poly = RegularPolygon((cx, cy), numVertices=6, radius=hex_size * 0.96, orientation=0,
                                      facecolor="#1f1c2b", edgecolor="#475569", linewidth=1.0)
                ax.add_patch(poly)
            continue

        hidden = show_fog and not bool(vis_map[i])
        fc = "#050912" if hidden else terrain_fill.get(t, "#101a2c")
        ec = "#131c2e" if hidden else terrain_edge.get(t, "#233552")
        poly = RegularPolygon((cx, cy), numVertices=6, radius=hex_size * 0.96, orientation=0,
                              facecolor=fc, edgecolor=ec, linewidth=0.9)
        ax.add_patch(poly)

        if not hidden and sup_own[i]:
            sup_col = "#38bdf8" if player == 0 else "#fb7185"
            sup_poly = RegularPolygon((cx, cy), numVertices=6, radius=hex_size * 0.90, orientation=0,
                                      facecolor=sup_col, edgecolor="none", alpha=0.08)
            ax.add_patch(sup_poly)

        if t == int(Terrain.DEPOT):
            owner = int(env.depot_owner[i])
            d_col = "#38bdf8" if owner == 0 else ("#fb7185" if owner == 1 else "#f59e0b")
            is_hq0 = i == env.layout.hq[0]
            is_hq1 = i == env.layout.hq[1]
            ring = RegularPolygon((cx, cy), numVertices=6, radius=hex_size * 0.78, orientation=0,
                                  facecolor="none", edgecolor=d_col, linewidth=1.8 if (is_hq0 or is_hq1) else 1.2)
            ax.add_patch(ring)
            if env.occ[i] < 0 and not hidden:
                lbl = "HQ-B" if is_hq0 else ("HQ-R" if is_hq1 else "MAG")
                ax.text(cx, cy, lbl, ha="center", va="center", color=d_col, fontsize=6.5, fontweight="bold", family="monospace")

    # Draw visible units
    for u in env.units:
        if not u.alive:
            continue
        if show_fog and u.owner != player and not vis_units[u.uid]:
            continue
        cx, cy = pixel_center(u.pos, size=hex_size)
        cy = -cy
        is_blue = u.owner == 0
        fill = "#0c3554" if is_blue else "#540b22"
        edge = "#34d399" if u.in_square else ("#fbbf24" if u.is_shaken else ("#38bdf8" if is_blue else "#fb7185"))
        box = FancyBboxPatch(
            (cx - 0.56, cy - 0.36), 1.12, 0.72,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.8 if u.in_square else 1.3,
            linestyle="--" if u.is_shaken else "-",
            zorder=4,
        )
        ax.add_patch(box)
        ax.text(cx, cy + 0.03, UNIT_CODES[u.utype], ha="center", va="center",
                color="#f8fafc", fontsize=6.8, fontweight="bold", family="monospace", zorder=5)

        # Compact HP bar below unit
        hp_frac = max(0.0, min(1.0, u.hp_frac))
        hp_col = "#10b981" if hp_frac > 0.5 else ("#f59e0b" if hp_frac > 0.25 else "#ef4444")
        ax.plot([cx - 0.45, cx - 0.45 + 0.90 * hp_frac], [cy - 0.48, cy - 0.48], color=hp_col, linewidth=2.0, zorder=5)

    min_x, max_x = min(xs_all) - 1.2, max(xs_all) + 1.2
    min_y, max_y = min(ys_all) - 1.2, max(ys_all) + 2.1
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal")
    ax.axis("off")

    # Sector header labels (WEST | CENTER | EAST) cleanly above top hex row
    span_x = max_x - min_x
    for frac, name in ((0.18, "WEST"), (0.50, "CENTER"), (0.82, "EAST")):
        ax.text(min_x + span_x * frac, max_y - 0.15, name, ha="center", va="top",
                color="#94a3b8", fontsize=8.0, fontweight="bold", family="monospace")

    side_lbl = "BLUE (South)" if player == 0 else "RED (North)"
    ax.set_title(
        f"{shape_spec.name} | {env.doctrine.key} | Turn {env.turn}/{env.doctrine.max_turns} | {side_lbl}\n"
        f"HP B:{int(env.hp_fraction(0)*100)}% R:{int(env.hp_fraction(1)*100)}% · "
        f"Morale B:{int(env.mean_morale(0)*100)}% R:{int(env.mean_morale(1)*100)}%",
        color="#e2e8f0",
        fontsize=8.5,
        fontweight="bold",
        pad=6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


class MLXVLMStaffBackend:
    """Apple Silicon MLX Vision-Language backend (e.g. ``mlx-community/Qwen3.5-4B-MLX-4bit``)."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        use_vision: bool = True,
        adapter_path: Path | None = None,
    ) -> None:
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        self.model_id = model_id
        self.use_vision = use_vision
        self.adapter_path = Path(adapter_path) if adapter_path else None
        suffix = f"VLM+{self.adapter_path.name}" if (use_vision and self.adapter_path) else ("VLM" if use_vision else "text")
        self.name = f"{Path(model_id).name}({suffix})"
        if self.adapter_path is not None and self.adapter_path.exists():
            self.model, self.processor = load(self.model_id, adapter_path=str(self.adapter_path))
        else:
            self.model, self.processor = load(self.model_id)
        self.config = load_config(self.model_id)

    def generate_with_image(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: Path | None = None,
        max_tokens: int = 200,
        temperature: float = 0.5,
    ) -> str:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        images = [str(image_path)] if (self.use_vision and image_path is not None) else []
        prompt_text = f"{system_prompt}\n\n{user_prompt}"
        try:
            formatted = apply_chat_template(
                self.processor,
                self.config,
                prompt_text,
                num_images=len(images),
                enable_thinking=False,
            )
        except TypeError:
            formatted = apply_chat_template(
                self.processor,
                self.config,
                prompt_text,
                num_images=len(images),
            )
        out = generate(
            self.model,
            self.processor,
            formatted,
            image=images if images else None,
            max_tokens=int(max_tokens),
            temp=float(temperature),
            verbose=False,
        )
        return str(out.text if hasattr(out, "text") else out)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 200,
        temperature: float = 0.5,
    ) -> str:
        return self.generate_with_image(
            system_prompt, user_prompt, image_path=None, max_tokens=max_tokens, temperature=temperature
        )


@dataclass
class VisionStaffAgent(HierarchicalStaffAgent):
    """Hierarchical General Staff that optionally renders and feeds a Fog-of-War map image to a VLM."""

    use_vision: bool = True
    render_dir: Path | None = None

    def issue_turn_order(self, env: WargameEnv, player: int) -> OperationalOrder:
        briefing = serialize_staff_briefing(env, player=player)
        if self.use_vision and hasattr(self.backend, "generate_with_image"):
            if self.render_dir is not None:
                img_path = self.render_dir / f"t{env.turn}_p{player}_{env.layout.board_shape}.png"
                render_tactical_map(env, player=player, out_path=img_path, show_fog=True)
                raw = self.backend.generate_with_image(
                    VISION_SYSTEM_PROMPT,
                    briefing,
                    image_path=img_path,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            else:
                with tempfile.TemporaryDirectory() as td:
                    img_path = Path(td) / "map.png"
                    render_tactical_map(env, player=player, out_path=img_path, show_fog=True)
                    raw = self.backend.generate_with_image(
                        VISION_SYSTEM_PROMPT,
                        briefing,
                        image_path=img_path,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                    )
        else:
            raw = self.backend.generate(
                SYSTEM_PROMPT,
                briefing,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )

        order = parse_operational_order(raw)
        self.current_order = order
        if env.record_history:
            env.history.append({
                "type": "staff_order",
                "turn": env.turn,
                "player": player,
                "posture": order.posture,
                "sector": order.sector,
                "priority": order.priority,
                "think": order.thinking[:220],
                "valid": order.valid_format,
                "model": self.backend.name,
                "vision": self.use_vision,
            })
        return order


def run_vision_ablation(
    model_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    sites: list[str] | None = None,
    theater: str = "schwerpunkt",
    n_games: int = 4,
    corps_checkpoint: Path | None = Path("results/checkpoints/doctrine_conditioned_ppo_seed42.pt"),
    seed: int = 42,
    output_dir: Path = Path("results/vision_ablation"),
) -> dict:
    """Compare Text-Only vs. Vision+Text on the exact same VLM weights & hard battle sites."""
    target_sites = sites or ["aspern_essling", "friedland", "berezina", "jena_auerstedt"]
    ckpt = corps_checkpoint if (corps_checkpoint is not None and corps_checkpoint.exists()) else None
    backend = MLXVLMStaffBackend(model_id=model_id, use_vision=True)

    results: dict[str, dict] = {"model_id": model_id, "theater": theater, "sites": target_sites, "modes": {}}
    t0 = time.time()

    for mode, use_vis in (("text_only", False), ("vision_plus_text", True)):
        backend.use_vision = use_vis
        agent = VisionStaffAgent(
            backend=backend,
            corps_checkpoint=ckpt,
            use_vision=use_vis,
            seed=seed,
        )
        site_scores: dict[str, dict] = {}
        all_wrs = []
        print(f"\n=== Vision Ablation | model={model_id} | mode={mode} ===")
        for idx, site in enumerate(target_sites):
            rng = np.random.default_rng(seed + idx * 17)
            wins = draws = losses = 0
            valid_orders = total_orders = 0
            for g in range(n_games):
                env = WargameEnv(doctrine=theater, seed=int(rng.integers(1 << 30)), board_shape=site, record_history=True)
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
                elif out == 0:
                    draws += 1
                else:
                    losses += 1
                for ev in env.history:
                    if ev.get("type") == "staff_order":
                        total_orders += 1
                        valid_orders += int(bool(ev.get("valid")))
            wr = round((wins + 0.5 * draws) / max(n_games, 1), 4)
            all_wrs.append(wr)
            site_scores[site] = {
                "win_rate": wr,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "valid_order_rate": round(valid_orders / max(total_orders, 1), 3),
            }
            print(f"  {site:<16} | wr={wr:.3f} ({wins}W/{draws}D/{losses}L) | valid={site_scores[site]['valid_order_rate']:.2f}")
        results["modes"][mode] = {
            "mean_win_rate": round(float(np.mean(all_wrs)), 4),
            "per_site": site_scores,
        }
        print(f"  --> Mean WR ({mode}): {results['modes'][mode]['mean_win_rate']:.3f}")

    results["elapsed_sec"] = round(time.time() - t0, 1)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_json = output_dir / "vision_ablation.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved vision ablation report to {out_json}")
    fig_path = plot_vision_ablation(results, output_dir / "vision_ablation.png")
    print(f"Wrote vision ablation figure to {fig_path}")
    return results


def plot_vision_ablation(results: dict, out_path: Path) -> Path:
    """Plot Text-Only vs. Vision+Text win rates per choke-point battle site."""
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

    sites = results["sites"]
    txt_wrs = [results["modes"]["text_only"]["per_site"][s]["win_rate"] for s in sites]
    vis_wrs = [results["modes"]["vision_plus_text"]["per_site"][s]["win_rate"] for s in sites]
    labels = [BOARD_SHAPES[s].name.split("(")[0].strip() if s in BOARD_SHAPES else s for s in sites] + ["Mean"]
    txt_wrs.append(results["modes"]["text_only"]["mean_win_rate"])
    vis_wrs.append(results["modes"]["vision_plus_text"]["mean_win_rate"])

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    b1 = ax.bar(x - w / 2, txt_wrs, w, label="Text-Only Briefing", color="#38bdf8")
    b2 = ax.bar(x + w / 2, vis_wrs, w, label="Vision (Rendered Hex Map) + Text", color="#10b981")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Win Rate vs. TacticalBot")
    ax.set_title(f"clausewitz-rl — Vision Ablation on {Path(results['model_id']).name} ({results['theater']})", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, loc="upper right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-Only vs. Vision+Text ablation on MLX VLM General Staff.")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    parser.add_argument("--sites", nargs="+", default=["aspern_essling", "friedland", "berezina", "jena_auerstedt"])
    parser.add_argument("--theater", default="schwerpunkt")
    parser.add_argument("--n-games", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/vision_ablation"))
    args = parser.parse_args()
    run_vision_ablation(
        model_id=args.model,
        sites=args.sites,
        theater=args.theater,
        n_games=args.n_games,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
