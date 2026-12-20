import numpy as np
import pandas as pd

from common import INK, RUST, TEAL, finish, plt

from .infer import OUT
from .study import METHODS


def main():
    d = (
        pd.read_csv(OUT / "errors.csv")
        .pivot(index="method", columns="error", values="n")
        .reindex(METHODS)
        .fillna(0)
    )
    kinds = ["correct", "retrieval", "invalid", "operation", "value"]
    d = d.reindex(columns=kinds, fill_value=0)
    fig, ax = plt.subplots(figsize=(10.2, 4.1), layout="constrained")
    y = np.arange(len(d))
    left = np.zeros(len(d))
    for k, name, c in zip(
        kinds,
        ["Grounded", "Wrong row", "Invalid call", "Operation", "Value"],
        [TEAL, "#6f8498", "#ebc375", RUST, "#ecd9cf"],
    ):
        bars = ax.barh(y, d[k], height=0.58, left=left, label=name, color=c)
        ax.bar_label(
            bars,
            labels=[str(int(v)) if v >= 6 else "" for v in d[k]],
            label_type="center",
            color="white" if k in ["correct", "operation", "retrieval"] else INK,
        )
        left += d[k]
    ax.set(
        yticks=y,
        yticklabels=[
            "BM25 + rule",
            "Ranker + rule",
            "Qwen direct",
            "Qwen + calculator",
            "+ argument checks",
            "TF-IDF logistic",
            "Confidence router",
        ],
        xlim=(0, max(left)),
        xticks=[],
    )
    ax.invert_yaxis()
    ax.set_title("Where the response failed   /   140 one-step questions", loc="left", pad=14)
    ax.legend(bbox_to_anchor=(0.5, -0.02), loc="upper center", frameon=False, ncol=5)
    finish(fig, OUT / "comparison.svg")


if __name__ == "__main__":
    main()
