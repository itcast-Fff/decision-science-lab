"""Shared local I/O and paired cluster intervals."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEED = 2026


def save(dest, rows):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix == ".json":
        dest.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    else:
        pd.DataFrame(rows).to_csv(dest, index=False, float_format="%.10g", lineterminator="\n")


def interval(delta, groups, reps=2000):
    index = pd.factorize(np.asarray(groups))[0]
    total = np.bincount(index, weights=np.asarray(delta, dtype=float))
    size = np.bincount(index)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(size), (reps, len(size)))
    low, high = np.quantile(total[draws].sum(1) / size[draws].sum(1), [0.025, 0.975])
    return dict(delta=np.mean(delta), low=low, high=high)
