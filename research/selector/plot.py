"""Two independent tests against stochastic Champion, on one score scale."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clausewitz.llm.route_report import read
from research.selector.games import OUT

PAPER, INK, TEAL, RED = "#faf9f3", "#142c3c", "#00675a", "#a42b45"
ROWS = [("visual", "Image + campaign + seat"), ("image", "Image only"),
        ("replay", "Bounded replay"), ("pg", "Policy gradient + replay"),
        ("latest", "Latest campaign only"), ("fixed", "Fixed center guidance"),
        ("greedy", "Greedy Champion"), ("blind", "Campaign + seat"),
        ("local", "Shuffled within site"), ("defer", "Champion self-play")]


def draw(root, dest):
    panels = [read(root / name)["levels"] for name in ("summary.json", "replication.json")]
    fig = plt.figure(figsize=(12, 7.2), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(720, 0))
    ax.axis("off")

    def label(x, y, message, color=INK, size=12, bold=False, align="left"):
        ax.text(x, y, message, va="center", ha=align, color=color, fontsize=size,
                fontweight="bold" if bold else "normal")

    label(36, 33, "CLAUSEWITZ / CONTINUAL LEARNING", RED, 10, True)
    label(36, 77, "Can a vision policy beat Champion?", size=26, bold=True)
    label(36, 121, "Game score against stochastic Champion PPO, playing both sides on every map.", size=13)
    label(36, 172, "Opening policy", bold=True)
    for i, (_, title) in enumerate(ROWS):
        label(36, 217+i*40, title, bold=i < 2)
    extent = max(abs(p*100-50) for levels in panels for k, _ in ROWS for p in levels[k])
    radius = max(4, 2*(int(extent/2)+1))
    for j, levels in enumerate(panels):
        middle = 474+432*j
        label(middle, 172, ("First test · 640 maps", "Replication · 960 maps")[j],
              bold=True, align="center")
        label(middle+258, 172, "Score", bold=True, align="right")

        def scale(p):
            return middle + (100*p-50)*146/radius

        for offset in (-radius, -radius/2, 0, radius/2, radius):
            x = scale(.5+offset/100)
            ax.plot([x, x], [196, 595], lw=1, color="#79939c" if not offset else "#c9d3d3")
            label(x, 614, f"{50+offset:.0f}%", size=10, align="center")
        for i, (k, _) in enumerate(ROWS):
            color = TEAL if i == j else INK
            y = 217 + i*40
            point, low, high = levels[k]
            ax.plot([scale(low), scale(high)], [y, y], lw=2.4, color=color)
            ax.scatter(scale(point), y, color=color, s=80 if i == j else 44, zorder=3)
            label(middle+258, y, f"{point:.2%}", color, bold=i == j, align="right")
    ax.plot([36, 1164], [638, 638], lw=1, color="#c9d3d3")
    label(36, 664, "Teal marks the primary policy in each test. Lines show 95% intervals over paired maps.", size=11)
    label(36, 691, "Shuffling gives that policy a different board from the same campaign, site and seat.", size=11)
    fig.savefig(dest, dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("research/data/selector.png"))
    args = parser.parse_args()
    draw(args.root, args.output)
