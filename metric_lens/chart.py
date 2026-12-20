"""Regenerate the README comparison with the data project's Matplotlib installation."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"


def draw():
    mpl.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "lens", "font.family": "DejaVu Sans"}
    )
    with (OUT / "scores.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    ink, teal, muted = "#132D42", "#007F72", "#536A7F"
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
    fig.subplots_adjust(left=0.199, right=0.97, top=0.69, bottom=0.18, wspace=0.23)
    fig.text(
        0.028,
        0.89,
        "Metric Lens  /  How much should the model decide?",
        color=ink,
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.029,
        0.8,
        "Exact plan and result matches   ·   Qwen2.5 Instruct Q4_K_M   ·   CPU inference",
        color=muted,
        fontsize=11,
    )
    labels = [
        "Rules",
        "Direct 0.5B",
        "Direct 1.5B",
        "Metric only 1.5B",
        "Hybrid",
        "Hybrid + checks",
    ]
    for ax, suite, title in [
        (a, "questions", "Development  /  60 queries"),
        (b, "challenge", "Challenge  /  30 queries"),
    ]:
        data = [r for r in rows if r["suite"] == suite]
        ax.set_title(title, loc="left", fontsize=12, pad=9, weight="bold", color=ink)
        ax.set(xlim=(0, 1.16), ylim=(5.6, -0.6))
        ax.set_axis_off()
        for i, row in enumerate(data):
            total = int(row["answerable"])
            count = int(row["correct"])
            ax.barh(i, 1, color="#E9F0F3", height=0.54)
            ax.barh(i, count / total, color=teal if i == 5 else "#8DAFC4", height=0.54)
            ax.text(1.04, i, str(count), va="center", color=ink, weight="bold")
            if ax is a:
                ax.text(-0.05, i, labels[i], ha="right", va="center", color=ink, fontsize=10)
    fig.text(
        0.029,
        0.054,
        "Answerable queries only. Final checks were revised on these examples. See the separate 30 refusal cases in scores.csv.",
        color=muted,
        fontsize=9,
    )
    fig.savefig(OUT / "comparison.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
