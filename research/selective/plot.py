"""Draw a matched example and the measured position effect from the saved predictions."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clausewitz.llm.route_report import read
from research.selective.boundary import panel, report
from research.selective.panel import OUT

INK, PAPER, TEAL, RED = "#142b3d", "#fbfaf5", "#056a60", "#a42a3f"


def draw(root, destination):
    folder = root / "boundary"
    data = panel(folder)
    summary = report(folder, data)
    answers = read(folder / "plain.json")["rows"]
    key = next(iter(data["plain"]))
    fig = plt.figure(figsize=(12, 6.25), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(625, 0))
    ax.axis("off")

    def label(x, y, msg, size=12, color=INK, bold=False, align="left"):
        ax.text(x, y, msg, color=color, fontsize=size, va="center", ha=align,
                fontweight="bold" if bold else "normal")

    label(45, 34, "CLAUSEWITZ  /  CONTINUAL VISION", 10, RED, True)
    label(45, 81, "The first column on the right", 25, bold=True)
    label(45, 121, "Qwen3.5-4B sees one image at a time. Which half contains the yellow ring?", 13)
    for i, (im, _) in enumerate(data["plain"][key]):
        x = 200 + 400*i
        artwork = fig.add_axes([(x-139)/1200, 178/625, 278/1200, 278/625])
        artwork.imshow(im, interpolation="nearest")
        artwork.axis("off")
        pick = answers[i]["choice"]
        color = TEAL if pick == int(i>0) else RED
        label(x, 475, f"Column {6+i}   /   Model chose " + ("right" if pick else "left"),
              12, color, True, "center")
        label(x, 531, f'{round(summary["plain"]["accuracy"][i]*16)} of 16 correct',
              18, color, True, "center")
    ax.plot([45, 1155], [563, 563], color="#bac5c9", linewidth=1)
    label(45, 590, f"Example {key} above. Counts cover all 16 new boards. Columns 7 and 8 both require “right”.", 11)
    fig.savefig(destination, dpi=150, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("research/data/seventh-column.png"))
    args = parser.parse_args()
    draw(args.root, args.output)
