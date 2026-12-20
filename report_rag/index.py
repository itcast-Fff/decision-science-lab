"""Query-conditioned evidence ranking within a specified report page."""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from urllib.request import urlretrieve

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from lab_utils import DATA, SEED

BASE = "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/"
STOP = set(
    "and or of is am are will was were would do does did has have had in for at over on by with to from an as be been a the that this how what which when if its".split()
)


def corpus(split):
    DATA.mkdir(exist_ok=True)
    target = DATA / (split + ".json")
    if not target.exists():
        tmp = target.with_suffix(".part")
        urlretrieve(BASE + target.name, tmp)
        json.loads(tmp.read_text(encoding="utf8"))
        tmp.replace(target)
    return json.loads(target.read_text(encoding="utf8"))


def chunks(page):
    # Keep the header at index zero: some reference annotations point to it.
    head = page["table"][0]
    for i, row in enumerate(page["table"]):
        body = (
            " | ".join(f"{h}: {v}" for h, v in zip(head[1:], row[1:])) if i else " | ".join(row[1:])
        )
        yield f"table_{i}", row[0] + " | " + body, row[0]
    for i, line in enumerate(page["pre_text"] + page["post_text"]):
        if line.strip() not in ("", "."):
            yield f"text_{i}", line, ""


@lru_cache(maxsize=24000)
def words(s):
    return tuple(w for w in re.findall("[a-z0-9]+", s.lower()) if w not in STOP)


def grams(ts):
    return Counter(w[i : i + 3] for w in ts for i in range(len(w) - 2))


def sim(a, b):
    return sum(n * b[k] for k, n in a.items()) / math.sqrt(
        max(1, sum(x * x for x in a.values()) * sum(x * x for x in b.values()))
    )


def features(question, page):
    docs = list(chunks(page))
    tokens = [words(s) for _, s, _ in docs]
    q = words(question)
    qset = set(q)
    years = {t for t in q if re.fullmatch(r"(19|20)\d\d", t)}
    phrases = set(zip(q, q[1:]))
    q3 = grams(q)
    df = Counter(t for ts in tokens for t in set(ts))
    n = len(tokens)
    length = max(1, sum(map(len, tokens)) / n)
    idf = {w: math.log((n + 1) / (df[w] + 0.5)) for w in qset}
    x = []
    for (key, _, label), ts in zip(docs, tokens):
        tf = Counter(ts)
        both = qset & tf.keys()
        bm = sum(
            idf[t] * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(ts) / length))
            for t in sorted(both)
        )
        tag = set(words(label))
        x.append(
            [
                bm,
                sim(q3, grams(ts)),
                len(both),
                len(both) / max(1, len(qset)),
                len(both) / max(1, len(tf)),
                len(phrases.intersection(zip(ts, ts[1:]))),
                len(years & both),
                len(years - both),
                sum(idf[t] for t in sorted(both)),
                int(key.startswith("table")),
                len(tag & qset),
                len(tag & qset) / max(1, len(tag)),
                len(tag),
                len(ts),
                sum(t.isdigit() for t in ts),
                int(key == "table_0"),
            ]
        )
    return [d[0] for d in docs], np.array(x, dtype=float)


def fit(train):
    mats, targets = [], []
    for page in train:
        ids, x = features(page["qa"]["question"], page)
        targets.extend(int(i in page["qa"]["gold_inds"]) for i in ids)
        mats.append(x)
    X = np.vstack(mats)
    trees = lambda: HistGradientBoostingClassifier(
        max_iter=65,
        learning_rate=0.08,
        max_leaf_nodes=12,
        min_samples_leaf=60,
        early_stopping=False,
        random_state=SEED,
    )
    with threadpool_limits(limits=2):
        return {
            "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=250)).fit(
                X, targets
            ),
            "no_structure": trees().fit(X[:, :9], targets),
            "full": trees().fit(X, targets),
        }


def ranks(s):
    return np.argsort(np.argsort(-s, kind="stable"), kind="stable") + 1


def scores(x, models, sizes=None):
    out = {"bm25": x[:, 0], "char3": x[:, 1]}
    # Model predictions can be batched, but rank fusion must restart for every question.
    blocks = [x] if sizes is None else np.split(x, np.cumsum(sizes)[:-1])
    out["rrf"] = np.concatenate(
        [1 / (10 + ranks(b[:, 0])) + 1 / (10 + ranks(b[:, 1])) for b in blocks]
    )
    for name, m in models.items():
        out[name] = m.predict_proba(x[:, :9] if name == "no_structure" else x)[:, 1]
    return out


def ranked(question, page, models):
    keys, x = features(question, page)
    with threadpool_limits(limits=2):
        s = scores(x, models)
    return {k: [keys[i] for i in np.argsort(-v, kind="stable")] for k, v in s.items()}
