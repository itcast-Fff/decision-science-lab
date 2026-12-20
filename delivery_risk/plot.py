"""Small multiples for the model decision and monthly base-rate shifts."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from prepare import OUT

INK, TEAL, GRAY, GRID = "#132D42", "#007F72", "#556C7E", "#DFE7ED"


def draw():
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.color": GRAY,
            "ytick.color": INK,
            "text.color": INK,
            "axes.titlecolor": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "svg.hashsalt": "olist",
        }
    )
    scores = pd.read_csv(OUT / "capacity.csv").query("budget == 10").set_index("model")
    monthly = pd.read_csv(OUT / "monthly_scores.csv").query("model == 'logistic'")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=0.165, right=0.965, top=0.69, bottom=0.19, wspace=0.34)
    fig.text(
        0.026, 0.89, "Delivery risk  /  Which orders earn a review?", fontsize=18, weight="bold"
    )
    fig.text(
        0.027,
        0.8,
        "33,368 orders   ·   3,400 reviews   ·   daily top 10% rounded up   ·   March – July 2018",
        fontsize=11,
        color=GRAY,
    )
    names = ["logistic", "full", "logistic_no_promise", "route", "logistic_static"]
    for i, (key, label) in enumerate(
        zip(
            names,
            ["Logistic", "Boosted trees", "LR w/o promise", "Route history", "LR w/o history"],
            strict=True,
        )
    ):
        hits = scores.loc[key, "hits"]
        left.barh(i, hits, height=0.57, color=TEAL if i == 0 else "#94B1C4")
        left.text(hits + 12, i, str(hits), va="center", weight="bold")
        left.text(-14, i, label, va="center", ha="right", fontsize=10)
    left.set(xlim=(0, 760), yticks=[], xticks=[])
    left.invert_yaxis()
    left.set_title("Missed deadlines flagged", loc="left", weight="bold", pad=10)
    right.set_title("Precision vs. monthly prevalence", loc="left", weight="bold", pad=10)
    right.yaxis.set_major_formatter(PercentFormatter(1, 0))
    right.set(ylim=(0, 0.54), xticks=range(5), xticklabels=["Mar", "Apr", "May", "Jun", "Jul"])
    right.grid(axis="y", color=GRID, lw=0.8)
    for field, color, label in [
        ("precision", TEAL, "Logistic queue"),
        ("prevalence", GRAY, "All orders"),
    ]:
        right.plot(range(5), monthly[field], lw=2.7, marker="o", ms=6, color=color, label=label)
    right.legend(frameon=False, loc="upper right", fontsize=9)
    fig.text(
        0.027,
        0.055,
        "Source  Olist  /  BR e-commerce   •   Miss = no recorded receipt by the promised day.    LR = logistic regression.",
        fontsize=9,
        color=GRAY,
    )
    fig.savefig(OUT / "queue.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
