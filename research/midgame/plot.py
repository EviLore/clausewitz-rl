"""Draw the forward-order comparison for the project overview."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clausewitz.llm.route_report import read
from research.midgame.games import OUT

PAPER, INK, TEAL, RED = "#faf9f3", "#142c3c", "#00675a", "#a42b45"
LABELS = {"anchor": "Replay + KL", "replay": "Reward replay", "sequential": "No memory",
          "blind": "Replay + KL, no image", "joint": "Joint reference"}


def draw(root, output):
    result = read(root / "summary.json")["orders"]["forward"]
    table = result["estimates"]
    fig = plt.figure(figsize=(12, 5.9), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(590, 0))
    ax.axis("off")

    def label(x, y, msg, size=12, color=INK, bold=False, align="left"):
        ax.text(x, y, msg, va="center", ha=align, color=color, fontsize=size,
                fontweight="bold" if bold else "normal")

    label(36, 35, "CLAUSEWITZ / CONTINUAL LEARNING", 10, RED, True)
    label(36, 82, "Does replay preserve mid-game decisions?", 25, bold=True)
    label(36, 126, "Four campaigns in forward order. Each player can switch away from center guidance on turn three.", 13)
    label(36, 185, "Training method", bold=True)
    label(1138, 185, "Changed", bold=True, align="right")
    for i, (key, name) in enumerate(LABELS.items()):
        color = TEAL if not i else INK
        label(36, 238+i*47, name, color=color, bold=not i)
        drift = result["methods"][key]["drift"]
        label(1138, 238+i*47, f"{drift:.1%}", color=color, bold=not i, align="right")
    for suffix, center, base, title in (("", 401, 50, "Score vs Champion"),
                                        ("_retention", 794, 0, "Retention (points)")):
        label(center, 185, title, bold=True, align="center")
        values = np.array([table[key+suffix] for key in LABELS])*100
        radius = max(2, 2*int(np.ceil(np.abs(values-base).max()/2)))
        for offset in (-radius, -radius/2, 0, radius/2, radius):
            x = center+offset*122/radius
            ax.plot([x, x], [211, 449], color="#8296a1" if offset == 0 else "#ccd5d4", lw=1)
            label(x, 468, f"{base+offset:.0f}"+("%" if base else ""), 10, align="center")
        for i, (mean, low, high) in enumerate(values):
            y = 238+i*47
            color = TEAL if not i else INK
            pos = center+(np.array([mean, low, high])-base)*122/radius
            ax.plot(pos[1:], [y, y], color=color, lw=2.3)
            ax.scatter(pos[0], y, color=color, s=60, zorder=3)
            label(center+215, y, f"{mean:.2f}%" if base else f"{mean:+.2f}",
                  color=color, bold=not i, align="right")
    ax.plot([36, 1164], [494, 494], lw=1, color="#c9d3d3")
    label(36, 522, "Retention measures how much earlier campaign scores changed from first learning to the final checkpoint.", 11)
    label(36, 552, "Changed is the share of earlier decisions that flipped. Lines show paired 95% intervals over 640 maps.", 11)
    fig.savefig(output, dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--output", type=Path, default=Path("research/data/midgame.png"))
    args = cli.parse_args()
    draw(args.root, args.output)
