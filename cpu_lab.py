"""Shared, deterministic CPU setup for the ranking experiments."""
import os
from pathlib import Path
import shutil
import time
from urllib.request import urlopen
import zipfile
import tarfile
import numpy as np
import torch
from common import DATA

SEED = 2026
THREADS = int(os.environ.get("LAB_THREADS", "2"))
KR_ROOTS = [
    "https://raw.githubusercontent.com/ShiningBrightLike/Recommendation_KuaiRand/1a71c51be5ed208e20ee089919158a06e72b0b7f/KuaiRand-Pure/data/",
    "https://raw.githubusercontent.com/Aylayan/KuaiRand_Pure/7f42a62767a40f24ada6be9602bc1af54ff2c4cf/data/raw/"
]
KR_FILES = {"log_standard_4_08_to_4_21_pure.csv": 83961282,
            "log_random_4_22_to_5_08_pure.csv": 87086116,
            "video_features_basic_pure.csv": 626669}
ADS_URL = "https://raw.githubusercontent.com/KStephenyang/IJCAI2018_pCVR/46b1b3887fcd69ce2e97f8a642fdf3ec48affddd/data/round1_ijcai_18_train_20180301.zip"


def configure():
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    np.random.seed(SEED)


def fetch(name, urls, size):
    DATA.mkdir(exist_ok=True)
    dest = DATA / name
    if dest.is_file() and dest.stat().st_size == size:
        return dest
    tmp = dest.with_suffix(".part")
    for url in urls * 2:
        try:
            print(f"Fetching {name} ...", flush=True)
            with urlopen(url, timeout=150) as res, tmp.open("wb") as f:
                shutil.copyfileobj(res, f)
            if tmp.stat().st_size == size:
                tmp.replace(dest)
                return dest
        except OSError as ex:
            print(ex)
        time.sleep(1)
    raise OSError(f"Place a fresh {name} in data/ as described in the project README.")


def kuai_files():
    archive = DATA / "KuaiRand-Pure.tar.gz"
    if archive.exists():
        with tarfile.open(archive) as tf:
            for member in tf:
                name = Path(member.name).name
                if name in KR_FILES and member.isfile() and not (DATA/name).exists():
                    with tf.extractfile(member) as src, (DATA/name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
    return [fetch(name, [r + name for r in KR_ROOTS], size) for name, size in KR_FILES.items()]


def ad_file():
    path = DATA / "ijcai.zip"
    if path.exists() and zipfile.is_zipfile(path):
        return path
    return fetch("ijcai.zip", [ADS_URL], 40897311)


def ci(values):
    """Paired bootstrap of a user mean."""
    r = np.random.default_rng(SEED)
    vals = np.asarray(values)
    means = [r.choice(vals, len(vals)).mean() for _ in range(1000)]
    return [float(vals.mean()), *np.quantile(means, [.025, .975]).tolist()]


def batches(n, size=4096):
    return torch.randperm(n).split(size)
