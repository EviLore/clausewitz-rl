"""Show all 128 held-out answers per checkpoint and one matched-prompt example."""

import argparse
import base64
import io
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research.intervention.games import OUT
from research.intervention.publish import crossings

INK, PAPER, MUTED = "#152b3b", "#fbfaf5", "#465d69"
HIT, MISS = "#14766f", "#b52e42"
LABELS = {"initial": "Starting model", "sequential": "16 new pairs",
          "replay": "12 new + 4 replay", "exposure": "12 new pairs"}


def figure(root, path):
    data = crossings(root)
    picks = {k: np.array(v) for k, v in data["choices"].items()}
    # First example where changing the flank alone breaks the sequential answer.
    correct = picks["sequential"] == [0, 1]
    world, member = np.argwhere(correct[:, 0] & ~correct[:, 1])[0]
    example = data["images"][2 * world][member]
    board = Image.open(io.BytesIO(base64.b64decode(example.split(",")[1])))
    fig = plt.figure(figsize=(12, 5.5), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1200), ylim=(550, 0))
    ax.axis("off")

    def label(x, y, text, size=11, color=INK, bold=False, align="left"):
        ax.text(x, y, text, color=color, ha=align, va="center",
                fontsize=size, fontweight="bold" if bold else "normal")

    label(35, 35, "CLAUSEWITZ  /  CONTINUAL VISION", 10, MISS, True)
    label(35, 79, "Where did Qwen forget the crossing?", 23, bold=True)
    label(35, 119, "Each checkpoint answered 128 questions on the same 16 new worlds. Only the visual projector was updated.", 12, MUTED)
    image_ax = fig.add_axes((35/1200, 157/550, 228/1200, 228/550))
    image_ax.imshow(board, interpolation="nearest")
    image_ax.axis("off")
    label(35, 417, "World " + str(131000 + world) + " · bottom start", 10, MUTED)
    label(35, 443, "After 16 new pairs", 11, bold=True)
    for f, side in enumerate(("left", "right")):
        answer = ("center", side)[picks["sequential"][world, f, member]]
        label(35, 468 + 24*f, f"Center or {side}?  {answer.capitalize()}", 11,
              HIT if f == 0 else MISS, True)
    for s, start in enumerate(("Bottom start", "Top start")):
        x = 485 + 344*s
        label(x+162, 166, start, 12, INK, True, "center")
        ax.plot([x, x+324], [185, 185], color="#b7c2bf", linewidth=1)
        for f, side in enumerate(("left", "right")):
            label(x+76+172*f, 204, f"Center or {side}?", 10, MUTED, False, "center")

    for i, (key, name) in enumerate(LABELS.items()):
        y = 248 + 63*i
        label(302, y, name, 11, bold=True)
        for g in range(4):
            x = 490 + 172*g
            hits = picks[key][:, g] == [0, 1]
            for m in (0, 1):
                for ok, color, marker in ((True, HIT, "s"), (False, MISS, "X")):
                    idx = np.flatnonzero(hits[:, m] == ok)
                    ax.scatter(x + idx*7, np.full(len(idx), y - 5 + m*10), marker=marker,
                               s=16 if ok else 28, c=color, linewidths=0)
            label(x+120, y, str(int(hits.sum())), 12, MISS if not hits.all() else INK, True)
    for x, ok, text in [(307, True, "Correct"), (424, False, "Miss")]:
        ax.scatter(x, 492, marker="s" if ok else "X", color=HIT if ok else MISS, s=36)
        label(x+14, 492, text, 10, MUTED)
    label(510, 492, "Counts out of 32. Each column of two marks is one world.", 10, MUTED)
    label(302, 518, "Upper mark · center opening       Lower mark · split openings", 10, MUTED)
    fig.savefig(path, dpi=160, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("research/data/forgetting.png"))
    args = parser.parse_args()
    figure(args.root, args.output)
