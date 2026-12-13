"""Show the difference between a remembered reward and a repeatable reward."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clausewitz.llm.route_report import read
from research.priority.learn import METHODS, OUT

INK, TEAL, RED, PAPER = "#142c3c", "#00675a", "#a42b45", "#faf9f3"


def draw(root, dest):
    summary = read(root / "summary.json")
    estimates = summary["estimates"]
    fig = plt.figure(figsize=(12, 6), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(600, 0))
    ax.axis("off")

    def label(x, y, s, size=12, color=INK, bold=False, align="left"):
        ax.text(x, y, s, va="center", ha=align, fontsize=size, color=color,
                fontweight="bold" if bold else "normal")

    label(36, 34, "CLAUSEWITZ / CONTINUAL LEARNING", 10, RED, True)
    label(36, 84, "Which games should a player remember?", 25, bold=True)
    label(36, 130, "Each policy remembers 48 maps and uses the same number of training updates.", 13)
    for x, title in [(36, "Replay rule"), (238, "Remembered advantage"), (716, "Score on 800 new maps")]:
        label(x, 196, title, bold=True)
    label(238, 229, "Training draws", 10, INK, True)
    label(416, 229, "Fresh draws", 10, TEAL, True)
    label(716, 229, "Mean and 95% interval", 10)
    mem = np.array([[summary["memory"][k][v] for v in ("apparent", "fresh")] for k in METHODS])*100
    scores = np.array([estimates[k+"_score"] for k in METHODS])*100
    low = min(-1, np.floor(mem.min()))
    high = np.ceil(mem.max()+1)
    zero = 238-low*309/(high-low)
    ax.plot([zero, zero], [257, 471], color="#78939f", lw=1)
    radius = max(2, int(np.ceil(abs(scores-50).max())))
    for val in (-radius, 0, radius):
        x = 872+val*137/radius
        ax.plot([x, x], [257, 471], lw=1, color="#78939f" if not val else "#c8d0cb")
        label(x, 487, f"{50+val}%", 10, align="center")
    for i, k in enumerate(METHODS):
        y = 291+73*i
        label(36, y, k.capitalize(), 13, bold=i == 2)
        for offset, v, color in zip((-13, 13), mem[i], (INK, TEAL), strict=True):
            width = v*309/(high-low)
            ax.barh(y+offset, width, left=zero, height=15, color=color)
            label(zero+max(0, width)+9, y+offset, f"{v:+.2f}", 11, color)
        mean, left, right = 872+(scores[i]-50)*137/radius
        ax.plot([left, right], [y, y], color=INK, lw=2)
        ax.scatter(mean, y, s=72, color=TEAL, zorder=3)
        label(1156, y, f"{scores[i, 0]:.2f}%", 13, bold=i == 2, align="right")
    ax.plot([36, 1164], [509, 509], color="#c8d0cb", lw=1)
    label(36, 537, "Left shows the training winner’s advantage in percentage points on the maps saved for replay.", 11)
    label(36, 567, "Right shows game score against Champion averaged over five seeds and all 24 campaign orders.", 11)
    fig.savefig(dest, dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--output", type=Path, default=Path("research/data/priority.png"))
    args = cli.parse_args()
    draw(args.root, args.output)
