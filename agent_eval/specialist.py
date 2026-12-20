"""Cheap CPU routing baseline trained on the public train split only."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from report_rag.index import corpus
from report_rag.reader import resolve, rule

from .infer import eligible

OPS = {
    "table_average": "AVG",
    "table_sum": "SUM",
    "table_max": "MAX",
    "table_min": "MIN",
    "add": "ADD",
    "subtract": "SUB",
    "divide": "DIV",
    "multiply": "MUL",
}


def predict_ops(cases):
    train = [p for p in corpus("train") if eligible(p)]
    assert not {p["filename"] for p in train} & {p["filename"] for p, _ in cases}
    labels = [OPS[p["qa"]["program"].partition("(")[0]] for p in train]
    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=10, max_iter=300),
    )
    with threadpool_limits(limits=2):
        clf.fit([p["qa"]["question"] for p in train], labels)
        scores = clf.predict_proba([p["qa"]["question"] for p, _ in cases])
    print("Operation classifier training questions:", len(train))
    return {
        p["id"]: (str(clf.classes_[np.argmax(s)]), float(max(s)))
        for (p, _), s in zip(cases, scores)
    }


def proposed(q, fields, op):
    default = rule(q, fields)
    return resolve(q, fields, op + " " + default.partition(" ")[2])
