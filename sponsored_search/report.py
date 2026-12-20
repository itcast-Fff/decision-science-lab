"""Compare CVR under the same time split and calibration rule, with user clusters."""

import json
import numpy as np
import pandas as pd
from experiments.shared import write_table, write_json
from .interest import KINDS
from .evaluation import metrics, calibrate, nll, blend_weight, clustered_delta

CONTRASTS = [
    ("din", "static"),
    ("din", "mean"),
    ("din", "agnostic"),
    ("din", "din2"),
    ("din", "tree"),
    ("tree_seq", "tree"),
    ("tree_din", "tree"),
    ("tree_din", "old_blend"),
    ("tree_din", "tree_static"),
    ("tree_static", "tree"),
    ("tree_mean", "old_blend"),
    ("tree_mean", "tree_static"),
    ("tree_din", "tree_mean"),
    ("tree_din", "tree_agnostic"),
    ("tree_din", "tree_din2"),
]


def report(cache, out, seeds):
    audit = json.loads((cache / "clicks.json").read_text())
    with np.load(cache / "clicks.npz") as d:
        keep = d["day"] >= 22
        day = d["day"][keep]
        select, cal, test = (day == i for i in (22, 23, 24))
        user = d["user"][keep][test]
        y = d["y"][keep].astype(float)
        length = (d["prior"][keep][test] > 0).sum(1)
        baselines = {key: d[key] for key in ("tree", "tree_seq", "deepfm")}
    t = y[test]
    splits = {
        "zero": length == 0,
        "one_two": (length > 0) & (length <= 2),
        "three_plus": length >= 3,
    }
    rows, segments, weights, curves = [], [], [], []
    losses = {}
    for seed in seeds:
        preds = dict(baselines)
        info = {}
        for kind in KINDS:
            key = f"ads_{kind}_{seed}"
            preds[kind] = np.load(cache / (key + ".npy")).astype("float64")
            meta = json.loads((cache / (key + ".json")).read_text())
            info[kind] = meta
            curves.extend(
                dict(model=kind, seed=seed, epoch=i + 1, valid=v)
                for i, v in enumerate(meta["curve"])
            )
        for name, source in [("old_blend", "deepfm")] + [("tree_" + k, k) for k in KINDS]:
            w, grid = blend_weight(y[select], preds["tree"][select], preds[source][select])
            weights.append(grid.assign(seed=seed, model=name))
            preds[name] = (1 - w) * preds["tree"] + w * preds[source]
            info[name] = {"weight": w}
        for key, p in preds.items():
            calibrated, slope, intercept = calibrate(p[cal], y[cal], p[test])
            summary = dict(
                model=key,
                seed=seed,
                valid=nll(y[select], p[select]).mean(),
                raw_loss=nll(t, p[test]).mean(),
                slope=slope,
                intercept=intercept,
                **metrics(t, calibrated),
            )
            summary.update(
                {k: v for k, v in info.get(key, {}).items() if k in ("epoch", "params", "weight")}
            )
            rows.append(summary)
            losses.setdefault(key, []).append(nll(t, calibrated))
            for name, mask in splits.items():
                segments.append(
                    dict(model=key, seed=seed, history=name, **metrics(t[mask], calibrated[mask]))
                )
    write_table(out / "per_seed.csv", rows)
    write_table(out / "blend_grid.csv", pd.concat(weights))
    write_table(out / "learning_curves.csv", curves)
    df = pd.DataFrame(rows)
    agg = df.groupby("model", sort=False)
    tab = agg[
        ["valid", "raw_loss", "logloss", "auc", "ap", "ece10", "expected_over_actual", "top10_lift"]
    ].mean()
    tab["loss_sd"] = agg.logloss.std()
    write_table(out / "metrics.csv", tab.reset_index())
    seg = (
        pd.DataFrame(segments)
        .groupby(["model", "history"], sort=False)[
            ["n", "trades", "logloss", "auc", "expected_over_actual", "ece10"]
        ]
        .mean()
    )
    write_table(out / "history.csv", seg.reset_index())
    means = {k: np.mean(v, axis=0) for k, v in losses.items()}
    contrasts = []
    for a, b in CONTRASTS:
        for name, mask in {"all": np.ones(len(t), bool), **splits}.items():
            mean, low, high = clustered_delta(user[mask], (means[a] - means[b])[mask])
            contrasts.append(dict(a=a, b=b, history=name, delta=mean, low=low, high=high))
    write_table(out / "contrasts.csv", contrasts)
    audit.update(
        seeds=list(seeds),
        test=len(t),
        test_users=len(np.unique(user)),
        empty=int((length == 0).sum()),
        selected_by_validation=tab.valid.idxmin(),
        prior_definition="strictly earlier clicks",
    )
    write_json(out / "protocol.json", audit)
    print(tab.round(7).to_string(), flush=True)
