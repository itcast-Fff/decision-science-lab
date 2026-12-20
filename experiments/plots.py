"""Editable text remains in SVG. Left: three seed runs. Right: paired user intervals."""

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from common import plt, finish, INK, TEAL, GREY, RUST


def draw(out, labels, comparisons, metric, sub, flag, x_title, delta_title, multiplier, digits):
    frame = pd.read_csv(out / "per_seed.csv")
    diffs = pd.read_csv(out / "contrasts.csv")
    diffs = diffs[diffs[sub] == flag].set_index(["a", "b"])
    fig, (main, right) = plt.subplots(
        1,
        2,
        figsize=(12.6, 6.4 if len(labels) > 11 else 5.6),
        gridspec_kw={"width_ratios": [1.16, 1]},
    )
    fig.subplots_adjust(wspace=0.78)
    for i, (key, label) in enumerate(labels.items()):
        vals = frame[frame.model == key][metric].values
        main.scatter(
            vals,
            i + np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else [i],
            s=18,
            alpha=0.55,
            color=GREY,
        )
        main.scatter([vals.mean()], [i], marker="D", s=31, color=TEAL, zorder=4)
    main.set(yticks=np.arange(len(labels)), yticklabels=labels.values(), xlabel=x_title)
    main.xaxis.set_major_locator(MaxNLocator(5))
    main.xaxis.set_major_formatter(FormatStrFormatter("%." + str(digits) + "f"))
    right.axvline(0, ls="--", lw=1, color=GREY)
    for j, (a, b, label) in enumerate(comparisons):
        r = diffs.loc[(a, b)]
        color = TEAL if r.low * r.high > 0 else RUST
        right.plot(np.array([r.low, r.high]) * multiplier, [j, j], lw=2, color=color)
        right.scatter(r.delta * multiplier, j, s=36, color=color, zorder=3)
    right.set(
        yticks=np.arange(len(comparisons)),
        yticklabels=[x[2] for x in comparisons],
        xlabel=delta_title,
    )
    right.xaxis.set_major_locator(MaxNLocator(5))
    for ax, title in [
        (main, "Test scores  /  diamond = mean"),
        (right, "Paired differences  /  95% intervals"),
    ]:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
        ax.set_title(title, loc="left", pad=16, color=INK)
        ax.margins(x=0.1, y=0.08)
    finish(fig, out / "comparison.svg")


def recommendation(out):
    names = dict(
        base="Original ranker",
        recent="Recent affinity",
        no_pos="No position",
        sas="+ SASRec",
        both="+ Both features",
        single="Single task",
        shared="Shared bottom",
        common_gate="One gate",
        mmoe="MMoE",
        cgc="One CGC",
        ple="PLE",
    )
    pairs = [
        ("sas", "base", "SASRec vs original"),
        ("sas", "recent", "SASRec vs affinity"),
        ("sas", "no_pos", "Position vs none"),
        ("mmoe", "common_gate", "MMoE vs one gate"),
        ("mmoe", "shared", "MMoE vs shared"),
        ("ple", "cgc", "PLE vs one CGC"),
        ("ple", "mmoe", "PLE vs MMoE"),
    ]
    draw(
        out,
        names,
        pairs,
        "ndcg5",
        "metric",
        "ndcg5",
        "NDCG@5  /  higher is better",
        "NDCG difference (× 1,000)",
        1000,
        3,
    )


def conversion(out):
    names = dict(
        tree="LightGBM",
        tree_seq="Tree + short window",
        static="Static MLP",
        mean="Mean pool",
        agnostic="No target",
        din2="DIN (2)",
        din="DIN (10)",
        old_blend="Tree + DeepFM",
        tree_static="Tree + MLP",
        tree_mean="Tree + mean",
        tree_agnostic="Tree + no target",
        tree_din2="Tree + DIN (2)",
        tree_din="Tree + DIN",
    )
    pairs = [
        ("din", "static", "DIN vs static"),
        ("din", "mean", "DIN vs mean pool"),
        ("din", "agnostic", "DIN vs no target"),
        ("din", "din2", "10 vs 2 clicks"),
        ("tree_seq", "tree", "Extra tree features"),
        ("tree_mean", "old_blend", "Tree + mean vs original"),
        ("tree_din", "old_blend", "Tree + DIN vs original"),
        ("tree_din", "tree_static", "Tree + DIN vs tree + MLP"),
        ("tree_din", "tree_mean", "Tree + DIN vs tree + mean"),
        ("tree_din", "tree_agnostic", "Tree + DIN vs no target"),
    ]
    draw(
        out,
        names,
        pairs,
        "logloss",
        "history",
        "all",
        "Calibrated log loss  /  lower is better",
        "Loss difference (× 10,000)",
        10000,
        5,
    )
