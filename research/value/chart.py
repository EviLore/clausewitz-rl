"""Reproducible paired hand-off figure for the study and the learning lab."""

from pathlib import Path

from clausewitz.llm.route_report import read
from research.value.games import OUT


def chart(summary, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    palette = {
        "combined": ("#af422d", "Combined", "o"),
        "guided": ("#006958", "Starting policy", "s"),
        "champion": ("#425974", "Champion", "D"),
    }
    ink = "#132f40"
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    ):
        fig = plt.figure(figsize=(11.2, 5.8), facecolor="#faf9f3")
        ax = fig.add_axes((0.083, 0.205, 0.88, 0.56), facecolor="#faf9f3")
        fig.text(
            0.04,
            0.912,
            "What happens as Qwen plays more moves?",
            color=ink,
            fontweight="bold",
            fontsize=20,
        )
        fig.text(
            0.04,
            0.85,
            "Average score against Champion on the same 32 starts, by opening player",
            color=ink,
            fontsize=12,
        )
        labels = [str(h["horizon"]) for h in summary["handoffs"]] + ["Full game"]
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.45, len(labels) - 0.55)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.tick_params(length=0, pad=9, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d2dcd7")
        ax.axvline(3.5, color="#a7b9b6", linestyle="--", linewidth=1)
        for i, (name, (color, title, symbol)) in enumerate(palette.items()):
            rows = [r["scores"][name] for r in summary["handoffs"]] + [
                summary["arena"]["players"][name]["interval"]
            ]
            x = [j + (i - 1) * 0.13 for j in range(len(labels))]
            y = [r[0] for r in rows]
            bars = [[m - lo for m, lo, hi in rows], [hi - m for m, lo, hi in rows]]
            ax.errorbar(
                x, y, yerr=bars, label=title, color=color, capsize=4, fmt=symbol, ms=8, elinewidth=1.7
            )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False, labelcolor=ink)
        fig.text(
            0.52,
            0.097,
            "Friendly moves before control returns to Champion",
            color=ink,
            ha="center",
            weight="bold",
        )
        fig.text(
            0.04,
            0.032,
            "Whiskers show 95% intervals over map pairs. The four shorter windows are exploratory. Full games have no hand-off.",
            fontsize=10,
            color="#425974",
        )
        fig.savefig(dest, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    chart(read(OUT / "summary.json"), Path("docs/data/value.png"))
