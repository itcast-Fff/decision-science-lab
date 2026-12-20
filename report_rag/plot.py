import numpy as np
import pandas as pd

from common import GREY, RUST, TEAL, finish, plt

from .study import OUT


def main():
    d = pd.read_csv(OUT / "metrics.csv").set_index("method")
    g = pd.read_csv(OUT / "segments.csv")
    labels = ["BM25", "Char trigrams", "RRF", "Logistic", "No structure", "Full ranker"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.9), layout="constrained")
    y = np.arange(len(d))
    for metric, color, name in [
        ("recall3", TEAL, "Recall@3"),
        ("complete3", RUST, "All evidence@3"),
    ]:
        x = d[metric].values
        a.scatter(x, y, c=color, s=40, label=name)
    a.set(
        yticks=y, yticklabels=labels, xlim=(0.44, 0.91), xlabel="Fraction of evidence or questions"
    )
    a.invert_yaxis()
    a.grid(axis="x", alpha=0.16)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    a.set_title("Page-level retrieval   /   883 questions", loc="left", pad=14)
    order = ["table", "text", "table+text"]
    for i, (key, color, name) in enumerate(
        [
            ("bm25", GREY, "BM25"),
            ("no_structure", RUST, "No structure"),
            ("full", TEAL, "Full ranker"),
        ]
    ):
        x = g[g.method == key].set_index("source").loc[order].recall3.to_numpy()
        bars = b.bar(np.arange(3) + (i - 1) * 0.26, x, width=0.245, label=name, color=color)
        b.bar_label(bars, fmt="%.2f", padding=2, fontsize=8.5)
    b.set(
        xticks=np.arange(3),
        xticklabels=["Table", "Text", "Mixed"],
        ylim=(0, 1.05),
        ylabel="Recall@3",
    )
    b.set_title("Where does structure help?", loc="left", pad=14)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=9)
    finish(fig, OUT / "comparison.svg")


if __name__ == "__main__":
    main()
