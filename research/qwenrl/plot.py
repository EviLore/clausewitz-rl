"""Show the paired change in switch preference and the actual gameplay test."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clausewitz.llm.route_report import read
from research.qwenrl.analysis import read_cells
from research.qwenrl.board import OUT
from research.qwenrl.learn import TEMP

INK, TEAL, RED, PAPER = "#142c3c", "#00675a", "#a42b45", "#faf9f3"


def draw(root, dest):
    summary = read(root / "summary.json")
    predictions = read_cells(root, read(root / "lock.json"))
    ids = sorted(predictions[0])
    series = []
    for stage in (0, 4):
        a,b = np.array([predictions[stage][i]["margins"] for i in ids]).T
        series.append(100/(1+np.exp((a-b)/(2*TEMP))))
    fig = plt.figure(figsize=(12, 5.7), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(570, 0))
    ax.axis("off")

    def label(x, y, s, size=12, color=INK, bold=False, align="left"):
        ax.text(x, y, s, va="center", ha=align, fontsize=size, color=color,
                fontweight="bold" if bold else "normal")

    label(36, 34, "CLAUSEWITZ  /  QWEN3.5-4B  /  CONTINUAL RL", 10, RED, True)
    label(36, 84, "Can Qwen learn to beat Champion?", 26, bold=True)
    label(36, 130, "After two turns, the model decides whether to keep the center strategy or switch to greedy play.", 13)
    label(36, 192, "Probability of switching", 15, bold=True)
    label(36, 226, f"{len(ids)} positions where the strategies scored differently", 11)
    label(618, 192, "Score against Champion", 15, bold=True)
    label(618, 226, "800 new maps, both seats, 95% intervals", 11)
    xmax = max(60, 10*np.ceil(np.max(series)/10))
    x = lambda v: 65+456*v/xmax
    for v in range(0, int(xmax)+1, 10):
        ax.plot([x(v)]*2, [260, 438], lw=1, color=RED if v == 50 else "#c8d0cb")
        label(x(v), 457, f"{v}%", 10, RED if v == 50 else INK, align="center")
    label(x(50), 249, "Switch →", 10, RED, True, "center")
    for i, samples in enumerate(series):
        y = 310+94*i
        lo,hi = np.percentile(samples, [10,90])
        mid = np.median(samples)
        color = (INK, TEAL)[i]
        label(50, y-29, ("Before RL", "After RL")[i], 12, color, True)
        ax.plot([x(min(samples)), x(max(samples))], [y]*2, lw=1.5, color=color)
        ax.plot([x(lo), x(hi)], [y]*2, lw=9, color=color, solid_capstyle="round")
        ax.scatter(x(mid), y, s=36, color=PAPER, zorder=4)
        label(x(mid), y-23, f"{mid:.1f}%", 12, color, True, "center")
    names = ["Trained Qwen", "Starting Qwen", "Keep center", "Switch", "Replay learner"]
    scores = np.asarray([summary["summary"][k] for k in
                         ("final", "initial", "center", "greedy", "head")])*100
    radius = max(2, np.ceil(abs(scores-50).max()))
    for v in (-radius, 0, radius):
        pos = 922+v*132/radius
        ax.plot([pos]*2, [260, 438], color=RED if not v else "#c8d0cb", lw=1)
        label(pos, 457, f"{int(50+v)}%", 10, RED if not v else INK, align="center")
    for i, name in enumerate(names):
        y = 273+i*38
        color = TEAL if i == 0 else INK
        label(618, y, name, 12, color, i == 0)
        mid, left, right = 922+(scores[i]-50)*132/radius
        ax.plot([left, right], [y]*2, color=color, lw=2)
        ax.scatter(mid, y, s=60, color=color, zorder=3)
        label(1164, y, f"{scores[i, 0]:.2f}%", 12, color, i == 0, "right")
    ax.plot([36, 1164], [482]*2, lw=1, color="#c8d0cb")
    label(36, 507, "Left shows the median, middle 80% and full range at the training temperature. A switch requires more than 50%.", 11)
    d = summary["details"]
    label(36, 537, f"Final Qwen switched on {d['switches']:,} of {d['eligible']:,} eligible boards. Scores also include {d['early']} games that ended before turn three.", 11)
    fig.savefig(dest, dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=OUT)
    cli.add_argument("--output", type=Path, default=Path("research/data/qwenrl.png"))
    args = cli.parse_args()
    draw(args.root, args.output)
