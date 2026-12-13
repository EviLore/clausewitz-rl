"""Compare column-seven labels and actual game-score changes on one aligned scale per task."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clausewitz.llm.route_report import read
from research.relearn.games import OUT

INK, PAPER, TEAL, RED = "#142d3c", "#f9f8f2", "#00675a", "#a42b45"
NAMES = {"start": "Starting projector", "ce": "Cross-entropy", "reward": "Expected reward",
         "blend": "Weight blend", "cutoff": "Fitted cutoff", "readout": "Visual readout",
         "gap": "Center gap", "exact": "True half"}


def draw(root, target):
    data = read(root / "summary.json")
    fig = plt.figure(figsize=(12, 6.4), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(640, 0))
    ax.axis("off")

    def label(x, y, text, size=12, color=INK, bold=False, align="left"):
        ax.text(x, y, text, color=color, ha=align, va="center", fontsize=size,
                fontweight="bold" if bold else "normal")

    label(40, 34, "CLAUSEWITZ / QWEN3.5-4B", 10, RED, True)
    label(40, 84, "Does learning the boundary help Qwen play?", 24, bold=True)
    label(40, 126, "The predicted half determines the order. Champion then plays the rest of the game.", 13)
    label(40, 185, "Policy", bold=True)
    label(286, 185, "Column 6", color=TEAL, bold=True)
    label(423, 185, "Column 7", color=RED, bold=True)
    label(549, 185, "/ 32", bold=True)
    label(684, 185, "Game score vs. starting projector", bold=True)
    limit = max(abs(x)*100 for k in NAMES for x in data["play"][k]["vs_start"])
    extent = int(limit)+1
    scale = 168/extent
    mid = 870
    for tick in (-extent, 0, extent):
        x = mid+tick*scale
        ax.plot([x, x], [207, 549], lw=1, color="#81939e" if not tick else "#d6ded9")
        label(x, 563, f"{tick:+d}" if tick else "0", 10, align="center")
    for i, (k, title) in enumerate(NAMES.items()):
        y = 228+43*i
        color = TEAL if k == "ce" else INK
        label(40, y, title, 12, color, k == "ce")
        counts = [32, 32] if k == "exact" else data["perception"][k]["counts"][1:3]
        for j, (count, shade) in enumerate(zip(counts, [TEAL, RED])):
            center = y - 8 + j*16
            ax.barh(center, 272, left=286, height=10, color="#dbe2de")
            ax.barh(center, 8.5*count, left=286, height=10, color=shade)
            label(585, center, str(count), 10, shade, True)
        point, low, high = [100*x for x in data["play"][k]["vs_start"]]
        ax.plot([mid+low*scale, mid+high*scale], [y, y], color=color, lw=2)
        ax.scatter(mid+point*scale, y, s=46, c=color)
        label(1150, y, f"{point:+.2f}" if i else "0.00", 12, color, k == "ce", "right")
    ax.plot([40, 1160], [584, 584], lw=1, color="#bac5c9")
    label(40, 611, "Game scores use all 128 positions. Lines show paired 95% intervals in percentage points.", 11)
    fig.savefig(target, dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("research/data/relearn.png"))
    args = parser.parse_args()
    draw(args.root, args.output)
