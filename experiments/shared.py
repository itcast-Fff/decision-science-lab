"""Small shared utilities. Raw data, matrices and model parameters stay local."""

import json
import numpy as np
import pandas as pd
import torch
from common import ROOT, DATA

SEEDS = (2026, 2027, 2028)


def tensors(x, n_train):
    mean = x[:n_train].mean(0)
    std = x[:n_train].std(0).clip(min=1e-6)
    return torch.tensor(np.clip((x - mean) / std, -6, 6), dtype=torch.float32)


def write_table(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.9g", lineterminator="\n")


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=float) + "\n", encoding="utf8"
    )


def paths(task, quick):
    cache = DATA / "experiments"
    out = cache / task if quick else ROOT / task / "experiments"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    return cache, out


def profile(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def log(msg):
    print(msg, flush=True)
