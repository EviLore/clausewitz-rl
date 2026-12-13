"""Pair whole-map score uncertainty with an actual color intervention."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from clausewitz.llm.route_report import read
from research.direct.arena import file, start
from research.direct.diagnose import swatches
from research.direct.games import OUT
from research.direct.policy import cells, image
from research.switch.plot import INK, TEAL, RED, PAPER


def example(root):
    swaps = read(root / "diagnostic" / "swap.json")["rows"]
    for key, trial in swaps.items():
        k = int(key)
        env = start(root, k)
        colors = swatches(env)
        actual = read(file(root / "answers", "replay", k))["rows"][0]
        if colors[actual["pick"]] == "pale" and colors[trial["pick"]] == "green":
            return k, env, actual, trial
    raise ValueError("No move followed the pale color")


def draw(root, dest):
    summary = read(root / "summary.json")
    stats = summary["test"]["stats"]
    swap = summary["visual"]["swap"]
    fig = plt.figure(figsize=(13, 6.3), facecolor=PAPER)

    def label(x, y, s, size=12, color=INK, bold=False, align="left"):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            ha=align,
            va="center",
            color=color,
            weight="bold" if bold else "normal",
        )

    label(0.035, 0.942, "CLAUSEWITZ     /     QWEN3.5-4B     /     DIRECT VISUAL PLAY", 10, RED, True)
    label(0.035, 0.856, "What happens when Qwen chooses the moves?", 24, bold=True)
    label(0.035, 0.736, "Score against Champion", 15, bold=True)
    label(0.035, 0.678, "40 new maps, both seats. Draws count half.", 11)
    labels = [
        ("champion", "Champion"),
        ("one", "One Qwen move"),
        ("replay", "Three moves"),
        ("sequential", "No replay"),
        ("readout", "Readout only"),
        ("mask", "Legal cells only"),
    ]
    x0, x1 = 0.202, 0.434

    def scale(v):
        return x0 + (v - 0.2) / 0.5 * (x1 - x0)

    for n in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        x = scale(n)
        fig.add_artist(plt.Line2D([x, x], [0.196, 0.61], color=RED if n == 0.5 else "#ccd6d4", lw=1))
        label(x, 0.16, f"{n:.0%}", 9, align="center")
    for i, (key, name) in enumerate(labels):
        y = 0.576 - i * 0.069
        v, a, b = stats[key]
        col = TEAL if key == "replay" else INK
        label(0.035, y, name, 11, col, key == "replay")
        label(0.5, y, f"{v:.2%}", 11, col, key == "replay", "right")
        fig.add_artist(plt.Line2D([scale(a), scale(b)], [y, y], color=col, lw=2))
        fig.add_artist(plt.Line2D([scale(v)], [y], marker="o", color=col, markersize=7))
    label(0.035, 0.075, "Lines show 95% intervals from resampling paired maps.", 10)
    label(0.55, 0.736, "Same position, different colors", 15, bold=True)
    label(0.55, 0.678, "Only the pale and green terrain fills trade places.", 11)
    k, env, first, second = example(root)
    for x, mask, row, title in [
        (0.55, False, first, "Original"),
        (0.768, "swap", second, "Colors exchanged"),
    ]:
        ax = fig.add_axes([x, 0.21, 0.191, 0.4])
        ax.axis("off")
        ax.imshow(image(env, mask), interpolation="nearest")
        h = cells(env)[row["actions"].index(row["pick"])]
        for c, w in [("white", 4), ("black", 2)]:
            ax.add_patch(Rectangle((32 * (h % 12), 32 * (h // 12)), 31, 31, fill=False, lw=w, color=c))
        label(x + 0.095, 0.175, title, 11, bold=True, align="center")
    label(
        0.55,
        0.105,
        f"Qwen followed the pale fill on {swap['followed_pale']} of {swap['both']} boards offering both colors.",
        10,
    )
    label(0.55, 0.06, f"Outlines show the first such example, test start {k + 1}.", 10)
    fig.savefig(dest, dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--output", type=Path, default=Path("research/data/direct.png"))
    args = cli.parse_args()
    draw(args.root, args.output)
