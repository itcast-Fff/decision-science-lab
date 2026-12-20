"""Freeze the original recall path and cache the exact same shortlist for every reranker."""

import numpy as np
import pandas as pd
import torch
from cpu_lab import configure
from .model import read, representations, train, features
from .evaluation import panel, top
from .sequence import histories
from .study import fit_ranker


def prepare(cache):
    configure()
    h, (early, late, valid, test), video, audit = read()
    users, videos, stats = representations(h, early, video)
    emb = train(early, users, videos)
    hist, counts = histories(pd.concat([h, early], ignore_index=True), len(users))
    data = {"seq": hist.numpy(), "tags": stats["tag"], "counts": stats["count"]}
    audit.update(counts)
    frames = [late, panel(valid), panel(test)]
    parts = []
    for key, d in zip(["train", "val", "test"], frames):
        z = features(d, stats, emb)
        audit[key + "_users"] = int(d.user_id.nunique())
        if key != "train":
            pool = top(d.user_id.values, z.tower.values, 10)
            data[key + "_denom"] = d.groupby("user_id", sort=True).long_view.sum().to_numpy()
            d = d.iloc[pool.ravel()]
            z = z.iloc[pool.ravel()]
        data[key + "_rows"] = d[["user_id", "video_id", "long_view", "is_click"]].to_numpy(
            dtype="int32"
        )
        data[key + "_x"] = z.to_numpy()
        parts.append(z)
    base = fit_ranker(parts[0], frames[0].long_view)
    for key, x in zip(["val", "test"], parts[1:]):
        data[key + "_base"] = base.predict_proba(x)[:, 1]
    np.savez(cache / "replay.npz", **data)
    return audit


def fit_sequences(cache, seeds):
    from .sequence import fit, dots
    from experiments.shared import log

    with np.load(cache / "replay.npz") as d:
        seq = torch.from_numpy(d["seq"])
        tags = d["tags"]
        rows = np.vstack([d[k + "_rows"] for k in ("train", "val", "test")])
    for seed in seeds:
        for position in (True, False):
            log(f"SASRec position={position}, seed {seed}")
            pair = fit(seq, tags, seed, position)
            np.save(cache / f"sas_{seed}_{int(position)}.npy", dots(pair, rows))
