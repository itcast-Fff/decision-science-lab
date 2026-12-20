"""Fetch the official MultiWOZ 2.2 train-service benchmark and matching timetable."""

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HOME = Path(__file__).resolve().parent
CACHE = HOME.parent / "data/rail"
OUT = HOME / "results"
REV = "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b"
BASE = f"https://raw.githubusercontent.com/budzianowski/multiwoz/{REV}/"


def obtain(key):
    dst = CACHE / key
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        temp = dst.with_suffix(".partial")
        for i in range(3):
            try:
                with urlopen(BASE + key, timeout=105) as response, temp.open("wb") as f:
                    shutil.copyfileobj(response, f)
                json.loads(temp.read_bytes())
                temp.replace(dst)
                break
            except (OSError, ValueError):
                if i == 2:
                    raise
                time.sleep(2**i)
    return json.loads(dst.read_bytes())


def timetable():
    return obtain("db/train_db.json")


def dialogues(split):
    keys = [f"data/MultiWOZ_2.2/{split}/dialogues_{i:03}.json" for i in (1, 2)]
    with ThreadPoolExecutor(2) as pool:
        return [d for group in pool.map(obtain, keys) for d in group]


def selected(split):
    return sorted(
        (d for d in dialogues(split) if "train" in d["services"]), key=lambda d: d["dialogue_id"]
    )


if __name__ == "__main__":
    print("Timetable", len(timetable()), flush=True)
    for part in ["dev", "test"]:
        print(part, len(selected(part)), flush=True)
