"""Load two independent public datasets. No raw identifiers leave the cache."""
import csv
import hashlib
import io
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT = ROOT / "results"
WATER = ("https://codeload.github.com/Leo-rojo/Analysis-of-Waterloo-IV-QoE-dataset/"
         "zip/2f07ad3dfb5dfdfb4cc02ccc03c79eac21a790e4")
LOG = "log_random_4_22_to_5_08_pure.csv"
MIRRORS = [
    "https://raw.githubusercontent.com/ShiningBrightLike/Recommendation_KuaiRand/"
    "1a71c51be5ed208e20ee089919158a06e72b0b7f/KuaiRand-Pure/data/",
    "https://raw.githubusercontent.com/Aylayan/KuaiRand_Pure/"
    "7f42a62767a40f24ada6be9602bc1af54ff2c4cf/data/raw/"
]
DIGEST = "60b80994da969cd53da4d50c37ba3dafd6fb185df804c92c8410df34845a9d2c"


def download(name, urls):
    CACHE.mkdir(exist_ok=True)
    dest = CACHE / name
    if dest.is_file():
        return dest
    part = dest.with_suffix(".part")
    for url in urls:
        try:
            with urlopen(url, timeout=150) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            part.replace(dest)
            return dest
        except OSError as error:
            print(error)
    raise OSError(f"Download manually to {dest}. See README.md")


def streaming():
    rows = []
    with ZipFile(download("water.zip", [WATER])) as arc:
        index, = [n for n in arc.namelist() if n.endswith("/WaterlooIV partial database/data.csv")]
        meta = pd.read_csv(arc.open(index)).drop(columns="individual_scores")
        folder = index.removesuffix("data.csv") + "streaming_logs/"
        for sid in meta.streaming_log:
            with io.TextIOWrapper(arc.open(folder + sid), encoding="utf-8") as f:
                for i, r in enumerate(csv.DictReader(f), 1):
                    rows.append((sid, i, float(r["chunk_duration"]), int(r["chunk_size"]),
                                 float(r["rebuffering_duration"]), float(r["vmaf"]),
                                 int(r["representation_index"])))
    chunks = pd.DataFrame(rows, columns=["streaming_log", "pos", "seconds", "nbytes",
                                         "stall_s", "vmaf", "level"])
    assert len(meta) == 1350 and meta.streaming_log.is_unique
    assert meta.groupby(["content","device","trace","encoding_profile","abr"]).size().eq(1).all()
    assert len(chunks) == 9450 and chunks.groupby("streaming_log").size().eq(7).all()
    assert chunks.seconds.eq(4).all() and chunks.nbytes.gt(0).all() and chunks.stall_s.ge(0).all()
    assert not meta.isna().any().any() and chunks.vmaf.notna().all()
    return meta, chunks


def behavior():
    src = download(LOG, [root + LOG for root in MIRRORS])
    with src.open("rb") as file:
        h = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != DIGEST:
        raise ValueError("Unexpected KuaiRand file. Check the mirror or use the pinned version.")
    raw = pd.read_csv(src, usecols=["tab","user_id","video_id","time_ms","date","is_rand",
                                    "play_time_ms","duration_ms"])
    assert raw.is_rand.eq(1).all() and len(raw) == 1186059
    feed = raw[raw.tab == 1]
    assert not feed.duplicated(["user_id","video_id","time_ms"]).any()
    valid = feed[(feed.duration_ms > 0) & (feed.play_time_ms > 0)].copy()
    valid["watched"] = valid[["duration_ms","play_time_ms"]].min(axis=1)
    audit = dict(raw=len(raw), feed=len(feed), zero_duration=int((feed.duration_ms == 0).sum()),
                 zero_watch_after_duration_filter=int(((feed.duration_ms > 0) &
                                                        (feed.play_time_ms == 0)).sum()),
                 valid=len(valid), over_duration=int((valid.play_time_ms > valid.duration_ms).sum()))
    return valid, audit
