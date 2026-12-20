"""Render measured dialogue and recovery comparisons with selectable SVG text."""

import numpy as np
import pandas as pd

from common import GREY, INK, TEAL, finish, plt

from .source import OUT


def main():
    d = pd.read_csv(OUT / "dialogues.csv").set_index("mode")
    f = pd.read_csv(OUT / "faults.csv").query("source=='annotated'")
    order = ["rules", "no_context", "no_memory", "no_scope", "first_write", "full"]
    pct = 100 * d.loc[order, "final_rate"].to_numpy()
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12, 4.1), layout="constrained", gridspec_kw={"wspace": 0.1}
    )
    y = np.arange(len(order))
    bars = a.barh(y, pct, color=[GREY] * 5 + [TEAL], height=0.56)
    a.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    a.set(
        yticks=y,
        yticklabels=[
            "Rules",
            "No previous text",
            "No slot memory",
            "No topic boundary",
            "First value only",
            "Full policy",
        ],
        xlim=(0, 74),
        xlabel="Exact final state (%)",
    )
    a.set_title("Dialogue state   /   489 test dialogues", loc="left", pad=14)
    a.invert_yaxis()
    names = ["stop", "blind", "no_replan", "no_check", "no_key", "full"]
    faults = ["timeout", "expired", "lost_ack", "stale_read", "restart"]
    scores = f.pivot(index="policy", columns="fault", values="rate").loc[names, faults].values
    from matplotlib.colors import LinearSegmentedColormap

    cm = LinearSegmentedColormap.from_list("completion", ["#f2eee9", TEAL])
    b.imshow(scores, cmap=cm, aspect="auto", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(scores):
        b.text(
            j,
            i,
            f"{100 * v:.0f}%",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if v > 0.5 else INK,
        )
    b.set(
        yticks=range(len(names)),
        yticklabels=[
            "Stop on error",
            "Blind retry",
            "No replan",
            "No lookup",
            "No idempotency",
            "Full policy",
        ],
        xticks=range(len(faults)),
        xticklabels=["Timeout", "Expired", "Lost ACK", "Stale read", "Restart"],
    )
    b.tick_params(axis="x", labelsize=8.6)
    b.set_title("Verified writes   /   271 annotated requests", loc="left", pad=14)
    b.set_xlabel("Injected fault, one per run")
    finish(fig, OUT / "overview.svg")


if __name__ == "__main__":
    main()
