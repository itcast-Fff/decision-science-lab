"""Rebuild the six retrieval baselines and paired comparisons on FinQA dev."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from lab_utils import DATA, ROOT, interval, save

from .index import corpus, features, fit, scores

OUT = ROOT / "report_rag/results"


def evaluate(gold, ranking):
    positions = [ranking.index(i) + 1 for i in gold if i in ranking]
    return dict(
        recall1=len(set(ranking[:1]) & gold) / len(gold),
        recall3=len(set(ranking[:3]) & gold) / len(gold),
        recall5=len(set(ranking[:5]) & gold) / len(gold),
        complete3=int(gold.issubset(ranking[:3])),
        complete5=int(gold.issubset(ranking[:5])),
        mrr=1 / min(positions) if positions else 0.0,
    )


def main():
    dev = corpus("dev")
    pages = {r["filename"] for r in dev}
    train = [r for r in corpus("train") if r["filename"] not in pages]
    print(f"Fit on {len(train)} questions", flush=True)
    models = fit(train)
    batches = [features(p["qa"]["question"], p) for p in dev]
    X = np.vstack([x for keys, x in batches])
    with threadpool_limits(limits=2):
        pred = scores(X, models, [len(keys) for keys, _ in batches])
    rows, top = [], {}
    start = 0
    for page, (keys, x) in zip(dev, batches):
        qid = page["id"]
        top[qid] = {}
        gold = set(page["qa"]["gold_inds"])
        source = "+".join(sorted({k.split("_")[0] for k in gold}))
        for method, s in pred.items():
            idx = np.argsort(-s[start : start + len(keys)], kind="stable")
            ranking = [keys[i] for i in idx]
            top[qid][method] = ranking[:5]
            rows.append(
                dict(
                    question=qid,
                    page=page["filename"],
                    source=source,
                    method=method,
                    **evaluate(gold, ranking),
                )
            )
        start += len(keys)
    save(DATA / "rankings.json", top)
    frame = pd.DataFrame(rows)
    metrics = ["recall1", "recall3", "recall5", "complete3", "complete5", "mrr"]
    for by, name in [(["method"], "metrics"), (["method", "source"], "segments")]:
        group = frame.groupby(by, sort=False)
        summary = group[metrics].mean()
        summary["questions"] = group.size()
        save(OUT / (name + ".csv"), summary.reset_index())
    contrasts = []
    for metric in ["recall3", "complete3", "mrr"]:
        wide = frame.pivot(index=["page", "question"], columns="method", values=metric)
        for method in pred:
            if method != "full":
                contrasts.append(
                    dict(
                        metric=metric,
                        baseline=method,
                        **interval(wide.full - wide[method], wide.index.get_level_values(0)),
                    )
                )
    save(OUT / "contrasts.csv", contrasts)
    save(
        OUT / "protocol.json",
        dict(
            train=len(train),
            dev=len(dev),
            pages=len(pages),
            chunks=len(X),
            missing=sum(
                len(set(p["qa"]["gold_inds"]) - set(batch[0])) for p, batch in zip(dev, batches)
            ),
        ),
    )
    print((OUT / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
