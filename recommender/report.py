"""Seed dispersion, paired intervals and task diagnostics on a fixed retrieval slate."""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from cpu_lab import ci
from experiments.shared import write_table, write_json
from .challengers import KINDS, by_user

CONTRASTS = [
    ("recent", "base"),
    ("sas", "recent"),
    ("both", "recent"),
    ("both", "sas"),
    ("sas", "base"),
    ("sas", "no_pos"),
    ("shared", "single"),
    ("mmoe", "common_gate"),
    ("mmoe", "shared"),
    ("ple", "cgc"),
    ("ple", "mmoe"),
    ("ple", "shared"),
    ("ple", "base"),
]


def report(cache, out, seeds):
    stats = json.loads((cache / "replay.json").read_text())
    with np.load(cache / "replay.npz") as d:
        va, te = d["val_rows"], d["test_rows"]
        vtrue, ttrue = d["val_denom"], d["test_denom"]
        base = np.r_[d["val_base"], d["test_base"]]
        lengths = (d["seq"] > 0).sum(1)[te[::10, 0]]
    assert len(te) == 10 * len(ttrue) and len(va) == 10 * len(vtrue)
    n = len(va)
    rows, by_seed, diagnostics, curves = [], {}, [], []
    for label in ("base", "recent", "no_pos", "sas", "both", *KINDS):
        by_seed[label] = []
        for seed in seeds:
            key = f"rec_{label}_{seed}"
            pred = base if label == "base" else np.load(cache / (key + ".npy"))
            pos = pred[:, 0] if pred.ndim == 2 else pred
            vr = by_user(va, vtrue, pos[:n])
            tr = by_user(te, ttrue, pos[n:])
            by_seed[label].append(tr)
            record = dict(
                model=label,
                seed=seed,
                val_ndcg5=np.nanmean(vr[:, 0]),
                val_loss=log_loss(va[:, 2], pos[:n].astype(float)),
                ndcg5=np.nanmean(tr[:, 0]),
                long5=tr[:, 1].mean(),
                recall5=np.nanmean(tr[:, 2]),
                long_auc=roc_auc_score(te[:, 2], pos[n:]),
                long_loss=log_loss(te[:, 2], pos[n:].astype(float)),
            )
            if label in KINDS:
                meta = json.loads((cache / (key + ".json")).read_text())
                record.update(params=meta["params"], epoch=meta["epoch"])
                curves.extend(
                    dict(model=label, seed=seed, epoch=i + 1, valid=v)
                    for i, v in enumerate(meta["curve"])
                )
                if pred.shape[1] > 1:
                    record.update(
                        click_auc=roc_auc_score(te[:, 3], pred[n:, 1]),
                        click_loss=log_loss(te[:, 3], pred[n:, 1].astype(float)),
                    )
                if meta["gates"]:
                    diagnostics.append(dict(model=label, seed=seed, **meta["gates"]))
            rows.append(record)
    df = pd.DataFrame(rows)
    write_table(out / "per_seed.csv", df)
    write_table(out / "learning_curves.csv", curves)
    write_json(out / "routing.json", diagnostics)
    group = df.groupby("model", sort=False)
    summary = group[
        [
            "val_ndcg5",
            "ndcg5",
            "long5",
            "recall5",
            "long_auc",
            "long_loss",
            "click_auc",
            "click_loss",
        ]
    ].mean()
    summary["ndcg_sd"] = group.ndcg5.std()
    write_table(out / "metrics.csv", summary.reset_index())
    means = {k: np.mean(v, axis=0) for k, v in by_seed.items()}
    segments = []
    for label, v in means.items():
        for lo, hi in [(0, 4), (5, 14), (15, 24)]:
            keep = (lengths >= lo) & (lengths <= hi)
            segments.append(
                dict(
                    model=label,
                    min_clicks=lo,
                    users=int(keep.sum()),
                    positive=int((ttrue[keep] > 0).sum()),
                    ndcg5=np.nanmean(v[keep, 0]),
                    long5=v[keep, 1].mean(),
                )
            )
    write_table(out / "history.csv", segments)
    deltas = []
    for a, b in CONTRASTS:
        for col, metric in enumerate(["ndcg5", "long5"]):
            diff = means[a][:, col] - means[b][:, col]
            center, low, high = ci(diff[np.isfinite(diff)])
            deltas.append(dict(a=a, b=b, metric=metric, delta=center, low=low, high=high))
    write_table(out / "contrasts.csv", deltas)
    stats.update(
        seeds=list(seeds),
        test_positive=int((ttrue > 0).sum()),
        test_shortlist=len(te),
        selected_by_validation=summary.val_ndcg5.idxmax(),
        stages="fixed retrieval, post-retrieval evaluation",
    )
    write_json(out / "protocol.json", stats)
    print(summary.round(6).to_string(), flush=True)
