"""Replay a batch of precomputed click-time features using the smaller calibrated tree."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from lightgbm import Booster
from common import DATA
from cpu_lab import THREADS


def score(batch):
    cfg = json.loads((DATA/"click_calibration.json").read_text())
    model = Booster(model_file=str(DATA/"click_tree.txt"))
    x = batch[cfg["columns"]]
    raw = model.predict(x,num_threads=THREADS)
    calibrated = expit(cfg["intercept"] + cfg["slope"]*logit(raw.clip(1e-7,1-1e-7)))
    margin = model.predict(x,raw_score=True,num_threads=THREADS)
    impacts = model.predict(x,pred_contrib=True,num_threads=THREADS)
    np.testing.assert_allclose(impacts.sum(1),margin,atol=1e-6)
    reason = np.abs(impacts[:,:-1]).argmax(1)
    return pd.DataFrame(dict(tree_p=raw,calibrated_p=calibrated,
                             main_feature=x.columns.to_numpy()[reason],
                             logit_contribution=impacts[np.arange(len(x)),reason]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=Path,default=DATA/"feature_batch.csv")
    args = parser.parse_args()
    scores = score(pd.read_csv(args.batch))
    scores.to_csv(DATA/"batch_scores.csv",index=False)
    print(scores.head().to_string(index=False))
    print(f"{len(scores)} predictions in data/batch_scores.csv. Tree contribution sums verified.")


if __name__ == "__main__":
    main()
