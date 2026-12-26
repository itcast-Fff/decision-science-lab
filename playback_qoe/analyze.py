"""Run from any directory with python playback_qoe/analyze.py."""
import json
import sqlite3
from math import ceil
from statistics import NormalDist
from contextlib import closing

import numpy as np
import pandas as pd

from sources import ROOT, CACHE, OUT, streaming, behavior

BASE = "RateBased"
CANDIDATE = "Rdos"


def session_tables(meta, chunks):
    with closing(sqlite3.connect(CACHE / "playback.sqlite")) as db:
        for name in ["hotspots","paired","sessions"]:
            db.execute(f"DROP VIEW IF EXISTS {name}")
        meta.to_sql("meta", db, if_exists="replace", index=False)
        chunks.to_sql("chunks", db, if_exists="replace", index=False)
        db.executescript((ROOT / "metrics.sql").read_text(encoding="utf-8"))
        return [pd.read_sql_query(f"SELECT * FROM {t}", db) for t in ("sessions","paired","hotspots")]


def summary(data, groups):
    return data.groupby(groups, as_index=False).agg(
        n=("mos","size"), stall_rate=("stalled","mean"), wait_s=("wait_s","mean"),
        p95_s=("wait_s",lambda a: a.quantile(.95)), wait_share=("wait_share","mean"),
        mos=("mos","mean"), mb=("mb","mean"), vmaf=("quality","mean"),
        switches=("switches","mean"), second_mb=("second_mb","mean"))


def paired_stats(pairs):
    # Keep each network trace intact. These 9 scenarios are a small, designed panel.
    diffs = ["d_mos","d_mb","d_wait","d_stall_pp","d_vmaf"]
    by_trace = pairs.groupby(["abr","trace"])[diffs].mean().reset_index()
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, 9, (10000,9))
    rows = []
    for abr, group in by_trace.groupby("abr"):
        for m in diffs:
            x = group[m].to_numpy()
            low, high = np.quantile(x[indices].mean(axis=1), [.025,.975])
            loo = (x.sum()-x)/(len(x)-1)
            rows.append([abr,m,x.mean(),low,high,loo.min(),loo.max()])
    return by_trace, pd.DataFrame(rows,columns=["abr","metric","delta","p025","p975","loo_min","loo_max"])


def replay(phone):
    """Choose one common ABR on eight networks, score it on the ninth."""
    folds = []
    for t in sorted(phone.trace.unique()):
        train = summary(phone[phone.trace != t],["abr"]).set_index("abr")
        ref = train.loc[BASE]
        feasible = train[(train.mb <= ref.mb) & (train.stall_rate <= ref.stall_rate)]
        chosen = feasible.mos.idxmax()
        test = summary(phone[phone.trace == t],["abr"]).set_index("abr")
        a,b = test.loc[chosen],test.loc[BASE]
        folds.append([t,chosen,a.mos-b.mos,100*(a.stall_rate-b.stall_rate),
                      a.mb,b.mb,100*(a.mb/b.mb-1)])
    return pd.DataFrame(folds,columns=["trace","choice","d_mos","d_stall_pp","mb","baseline_mb","mb_pct"])


def trigger_curve(logs):
    """Request chunk 2 if playback lasts strictly beyond the trigger instant."""
    rows = []
    for lo,hi in [(28,32),(28,29),(28,61)]:
        keep = logs.duration_ms.between(lo*1000, hi*1000, inclusive="left")
        x = logs.loc[keep]
        for period, seg in [("all",x),("early",x[x.date<20220505]),("late",x[x.date>=20220505])]:
            w = seg.watched
            for ms in range(0,3500,500):
                request = w > ms
                unplayed = request & (w <= 4000)
                rows.append([lo,hi,period,len(seg),seg.user_id.nunique(),seg.video_id.nunique(),
                             ms,4000-ms,request.sum(),unplayed.sum(),1-request.mean(),
                             unplayed.mean(),(w>4000).mean()])
    return pd.DataFrame(rows,columns=["min_s","upper_s_exclusive","period","n","users","videos",
                                     "trigger_ms","lead_ms","requests","unused_requests",
                                     "avoid_share","unused_share","reach_second"])


def sample_size(baseline=.05, margin=.003, power=.8, alpha=.025):
    """One-sided non-inferiority planning, first eligible session per user."""
    q = NormalDist().inv_cdf
    return ceil(2*baseline*(1-baseline)*(q(1-alpha)+q(power))**2/margin**2)


def run():
    OUT.mkdir(exist_ok=True)
    meta, chunks = streaming()
    logs, audit = behavior()
    s,pairs,hot = session_tables(meta,chunks)
    phone = s[s.device=="phone"]
    assert len(s)==1350 and len(phone)==450 and len(pairs)==450
    assert pairs.groupby(["abr","trace"]).size().eq(10).all()
    assert np.isclose(hot.share.sum(),1)
    bytrace, effects = paired_stats(pairs)
    curves = trigger_curve(logs)
    q = curves[(curves.upper_s_exclusive==32)&(curves.period=="all")].copy()
    folds = replay(phone)
    strategies = summary(s,["device","abr"])
    traffic = strategies[strategies.device=="phone"][["abr","second_mb"]].merge(
        q[["trigger_ms","avoid_share"]],how="cross")
    traffic["scenario_mb_per_1k"] = 1000*traffic.second_mb*traffic.avoid_share
    position = chunks.merge(phone[["streaming_log","abr"]],on="streaming_log")
    position = position.groupby(["abr","pos"],as_index=False).agg(
        total_wait_s=("stall_s","sum"),mean_bytes=("nbytes","mean"),n=("pos","size"))
    tables = dict(strategies=strategies, by_network=summary(phone,["trace","abr"]),
                  hotspots=hot, positions=position, deltas=bytrace, uncertainty=effects,
                  holdout=folds, triggers=curves, scenario=traffic)
    for key, data in tables.items():
        data.to_csv(OUT/(key+".csv"), index=False, float_format="%.8f")
    audit.update(sessions=len(s),chunks=len(chunks),phone=len(phone),pairs_per_strategy=90,
                 top3_share=hot.share.head(3).sum(), sample_per_arm=sample_size())
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(audit,indent=2))
    return tables


if __name__ == "__main__":
    tables = run()
    from report import render
    render(tables)
