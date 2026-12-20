"""Exact single-user MIPS over all items. This demo has no ground truth for unseen pairs."""
import argparse
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import DATA


def lookup(user, video, k):
    scores = video @ user
    ids = np.argpartition(-scores,k-1)[:k]
    return ids[np.argsort(-scores[ids],kind="stable")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user",type=int,default=42)
    args = parser.parse_args()
    with np.load(DATA/"rec_vectors.npz") as model:
        users,videos = model["user"],model["video"]
    with threadpool_limits(limits=1):
        print("Candidate IDs:",lookup(users[args.user],videos,10))
        times = []
        for u in users[:500]:
            start = time.perf_counter()
            lookup(u,videos,10)
            times.append((time.perf_counter()-start)*1000)
        print("Local matrix-vector + top10, 500 calls, p50/p95 ms:",np.percentile(times,[50,95]))


if __name__ == "__main__":
    main()
