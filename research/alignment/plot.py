"""Show one corrected answer and the complete held-out column-seven result."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clausewitz.llm.route_report import read
from research.alignment.analysis import load, selection
from research.alignment.probe import OUT, transform
from research.alignment.worlds import natural

INK, PAPER, TEAL, RED = "#142b3d", "#fbfaf5", "#056a60", "#a42a3f"


def draw(root, output):
    plan = selection(root)
    if plan != read(root / "selection.json"):
        raise ValueError("Selection mismatch")
    methods = ("plain", plan["control"], plan["selected"])
    cases = natural(root)
    scores = load(root, "test", cases, methods)
    left, _, right = [scores[m][0][:, 2] for m in methods]
    j = next(i for i in range(len(right)) if not left[i] and right[i])
    (seed, _), board = cases[4*j+2]
    fig = plt.figure(figsize=(12, 6.4), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(640, 0))
    ax.axis("off")

    def label(x, y, message, size=12, color=INK, bold=False, align="left"):
        ax.text(x, y, message, color=color, fontsize=size, va="center", ha=align,
                fontweight="bold" if bold else "normal")

    label(38, 35, "CLAUSEWITZ  /  VISION     +     QWEN3.5-4B", 10, RED, True)
    label(38, 82, "Which half contains the yellow ring?", 25, bold=True)
    label(38, 124, "The ring is in column seven, just right of center. The model sees each image separately.", 13)
    for i, key in enumerate(methods):
        x = 206 + i*394
        img = transform(board, key)
        art = fig.add_axes([(x-img.width/2)/1200, 154/640, img.width/1200, img.height/640])
        art.imshow(img, interpolation="nearest")
        art.axis("off")
        title = ("Original", "Outer padding", "Center gutter")[i]
        correct = scores[key][0][:, 2]
        answer, color = ("right", TEAL) if correct[j] else ("left", RED)
        label(x, 166, title, 14, INK, True, "center")
        label(x, 514, "Model chose " + answer, 13, color, True, "center")
        label(x, 555, f"{int(sum(correct))} of 32 correct", 18, INK, True, "center")
    ax.plot([38, 1162], [584, 584], color="#bac5c9", linewidth=1)
    label(38, 612, f"Board {seed} shown. Both padded views use {plan['width']} extra pixels of width. Counts cover all 32 new boards.", 11)
    fig.savefig(output, dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("research/data/alignment.png"))
    args = parser.parse_args()
    draw(args.root, args.output)
