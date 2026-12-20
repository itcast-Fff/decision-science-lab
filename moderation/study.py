"""Compare a capped review queue to automated decisions on unseen message templates."""
import csv
import re
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from common import INK, TEAL, RUST, GREY, finish, output, plt, save_json, source

CAP = .05
LIMIT = .005


def template(text):
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text.casefold())
    text = re.sub(r"\d+", " NUM ", text)
    return " ".join(re.findall(r"\w+", text))


def partitions(frame):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=2026)
    folds = [idx for _,idx in cv.split(frame, frame.spam, frame.template)]
    return np.concatenate(folds[:3]), folds[3], folds[4]


def upper(k, n):
    """One-sided Clopper-Pearson upper bound, under independent template groups."""
    return 1.0 if k == n else float(beta.ppf(.95, k+1, n-k))


def route(scores, high, low, capacity):
    block = scores >= high
    eligible = np.flatnonzero((scores >= low) & ~block)
    top = eligible[np.argsort(-scores[eligible],kind="stable")[:int(len(scores)*capacity)]]
    review = np.zeros(len(scores), bool)
    review[top] = True
    return block, review


def evaluate(frame, scores, high, low, capacity, sensitivity=.9, specificity=.99):
    block, review = route(scores, high, low, capacity)
    bad = frame.spam.to_numpy(bool)
    groups = frame.template.to_numpy()
    n_good = int((~bad).sum())
    false = block & ~bad
    harmed = len(set(groups[false]))
    clean = len(set(groups[~bad]))
    false_expected = false.sum() + (1-specificity) * (review & ~bad).sum()
    missed = (bad & ~block & ~review).sum() + (1-sensitivity) * (review & bad).sum()
    loss = 1000*(15*false_expected + missed + .05*review.sum())/len(bad)
    return dict(high=high, low=low, cap=capacity, blocked=int(block.sum()), reviewed=int(review.sum()),
                auto_false=int(false.sum()), good_messages=n_good, affected_templates=harmed,
                good_templates=clean, auto_fpr_upper=upper(harmed,clean),
                spam=int(bad.sum()), auto_caught=int((block & bad).sum()),
                reviewed_spam=int((review & bad).sum()), expected_recall=1-missed/bad.sum(),
                expected_false=false_expected, expected_missed=missed, loss_per_1000=loss)


def tune(valid, scores):
    results = []
    for high in (.4,.5,.6,.7,.8,.9,.95,.99,1.01):
        for low in (.03,.06,.1,.15,.2,.3,.4,.5):
            if low < high:
                results.append(evaluate(valid,scores,high,low,CAP))
    table = pd.DataFrame(results)
    eligible = table[(table.auto_fpr_upper<=LIMIT) | (table.high>1)]
    return table, eligible.sort_values(["loss_per_1000","high","low"], ascending=[True,False,False]).iloc[0]


def chart(rows, dest):
    fig, (left,right) = plt.subplots(1,2,figsize=(10.6,3.8))
    fig.subplots_adjust(wspace=.39)
    x = rows.cap*100
    for ax, y, color, title, label in [
        (left, 100*rows.expected_recall, TEAL,"Spam caught","Expected recall (%)"),
        (right, rows.loss_per_1000, RUST,"Weighted loss","Scenario cost per 1,000 messages")]:
        ax.plot(x,y,color=color,marker="o",lw=2.5)
        ax.axvline(100*CAP,ls="--",color=GREY,lw=1.2)
        ax.set_title(title,loc="left",pad=14)
        ax.set(xlabel="Review ceiling (%)",ylabel=label,xticks=x)
        ax.grid(axis="y",alpha=.18)
    finish(fig, dest)


def run():
    out = output("moderation")
    df = pd.read_csv(source("messages.tsv"), sep="\t", names=["label","text"],
                     quoting=csv.QUOTE_NONE)
    if len(df)!=5574 or set(df.label)!={"ham","spam"}:
        raise ValueError("Use the pinned SMS mirror in sources.json.")
    df["spam"] = (df.label=="spam").astype(int)
    df["template"] = df.text.map(template)
    train, valid, test = (df.iloc[i] for i in partitions(df))
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),
                                          min_df=2,sublinear_tf=True),
                          LogisticRegression(C=8,max_iter=500,solver="liblinear",random_state=2026))
    model.fit(train.text,train.spam)
    search, best = tune(valid, model.predict_proba(valid.text)[:,1])
    search.to_csv(out/"validation.csv",index=False)
    scores = model.predict_proba(test.text)[:,1]
    high, low = float(best.high), float(best.low)
    rows = []
    for method, params in [("auto_0.50",(.5,.5,0)), ("review_only",(1.01,0,CAP)),
                           ("hybrid",(high,low,CAP))]:
        rows.append(dict(policy=method,**evaluate(test,scores,*params)))
    pd.DataFrame(rows).to_csv(out/"test.csv",index=False)
    budgets = pd.DataFrame([evaluate(test,scores,high,low,cap) for cap in (0,.01,.02,.03,.05,.08,.1)])
    budgets.to_csv(out/"capacity.csv",index=False)
    scenarios = []
    for sens, spec in [(.75,.95),(.90,.99),(1.,1.)]:
        scenarios.append(dict(sensitivity=sens,specificity=spec,
                              **evaluate(test,scores,high,low,CAP,sens,spec)))
    pd.DataFrame(scenarios).to_csv(out/"review_quality.csv",index=False)
    chart(budgets, out/"queue.svg")
    mix = [dict(split=name,messages=len(d),templates=d.template.nunique(),spam=int(d.spam.sum()))
           for name,d in zip(["train","valid","test"],[train,valid,test])]
    save_json(dict(splits=mix,high=high,low=low,ap=average_precision_score(test.spam,scores),
                   test_auto_guardrail=bool(rows[-1]["auto_fpr_upper"]<=LIMIT)),out/"summary.json")
