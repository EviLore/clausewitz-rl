"""Show selection uncertainty and test effects against the locked fixed policy."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from clausewitz.llm.route_report import read
from research.decisions.analysis import action_table
from research.decisions.games import OUT

LABELS = ("Center", "Offered flank", "Unguided", "Default center")
INK, MUTED, TEAL = "#14253b", "#56667d", "#006e80"


def render(root, destination):
    report = read(root / "summary.json")
    model = read(root / "policy.json")["projector"]
    selected = action_table(model)
    stability = np.array(report["stability"]["table"]).T
    effects = np.array([report[k]["metrics"]["vs_fixed"] for k in ("controlled", "ordinary")]
                       + [report["all"]["vs_fixed"]]) * 100

    with plt.rc_context({"text.color": INK, "font.size": 11,
                         "xtick.color": MUTED, "ytick.color": INK}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.9), width_ratios=(.85, 1))
        fig.subplots_adjust(left=.145, right=.965, top=.72, bottom=.23, wspace=.62)
        fig.text(.022, .90, "Does the map change which choice pays off?",
                 weight="bold", fontsize=18)
        fig.text(.022, .82, "Frozen visual projector   /   Champion vs. TacticalBot   /   Four possible orders",
                 color=MUTED)
        ax.set_title("How often each action was selected", fontsize=12,
                     loc="left", weight="bold", pad=12)
        ax.imshow(stability, cmap="Blues", aspect="auto", vmin=0., vmax=.65)
        ax.set_xticks([0, 1], ["Center open", "Flank open"])
        ax.set_yticks(range(4), LABELS)
        for i, j in np.ndindex(stability.shape):
            chosen = i == selected[j]
            ax.text(j, i, f"{100*stability[i,j]:.1f}%" + (" *" if chosen else ""),
                    ha="center", va="center", color="white" if stability[i,j]>.33 else INK,
                    weight="bold" if chosen else "normal")
        for plot in (ax, bx):
            plot.tick_params(length=0, pad=7)
            for spine in plot.spines.values():
                spine.set_visible(False)
        bx.set_title("Test score gain over fixed choice", fontsize=12,
                     loc="left", weight="bold", pad=12)
        bx.set_yticks(range(3), ["Controlled", "Ordinary", "Combined"])
        bx.set_ylim(2.5, -.5)
        bx.grid(axis="x", color="#e5eaf0")
        bx.set_axisbelow(True)
        bx.axvline(0., color=MUTED, ls="--")
        limit = max(2, np.ceil(np.abs(effects).max()*1.25))
        bx.set_xlim(-limit, limit)
        for y, (mid, lo, hi) in enumerate(effects):
            bx.errorbar(mid, y, xerr=[[mid-lo], [hi-mid]], fmt="o", capsize=4,
                        color=TEAL if y == 2 else MUTED, lw=2)
            bx.text(mid, y-.2, f"{mid:+.2f}", va="center", ha="center", weight="bold")
        fig.text(.022, .057, "* Chosen on original data. Frequencies from 20,000 resamples.",
                 color=MUTED, fontsize=10)
        fig.text(.565, .057, "Percentage points with paired 95% intervals.",
                 color=MUTED, fontsize=10)
        fig.savefig(destination, dpi=140, bbox_inches="tight", pad_inches=.18)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path("research/data/decisions.png"))
    args = parser.parse_args()
    render(args.root, args.output)
