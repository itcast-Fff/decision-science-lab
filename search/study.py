"""Reconstruct search sessions and audit sensitivity to click definitions."""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from common import INK, TEAL, RUST, GREY, finish, output, plt, save_json, source

FIELDS = ["clicked","first_window","ranked","within10","engaged","strict_later"]
SQL = Path(__file__).with_name("sessions.sql").read_text(encoding="utf-8")


def sessions(logs):
    logs = logs.rename(columns={"group":"grp"}).drop_duplicates("uuid").copy()
    if logs.groupby("session_id").grp.nunique().max() > 1:
        raise ValueError("Group changes within sessions. Resolve before comparison.")
    time = pd.to_datetime(pd.to_numeric(logs.pop("timestamp")).astype("int64").astype(str),
                          format="%Y%m%d%H%M%S", utc=True)
    logs["ts"] = time.astype("int64") // 10**9
    with sqlite3.connect(":memory:") as db:
        logs.to_sql("logs", db, index=False)
        db.execute("CREATE INDEX evt ON logs(action, session_id, page_id)")
        data = pd.read_sql_query(SQL,db)
    data["day"] = pd.to_datetime(data.ts,unit="s",utc=True).dt.strftime("%Y-%m-%d")
    data["bucket"] = pd.cut(data.n_results, [-1,0,5,10,np.inf], labels=["0","1-5","6-10","11+"])
    return data


def metrics(frame, keys):
    grouped = frame.groupby(keys, observed=True)
    result = grouped[FIELDS].mean()
    result["sessions"] = grouped.size()
    result["searches"] = grouped.searches.sum()
    result["zero_rate"] = grouped.zeros.sum() / result.searches
    result["single_search_share"] = grouped.searches.apply(lambda x: (x==1).mean())
    return result


def decomposition(frame):
    tab = frame.groupby(["bucket","grp"], observed=True).clicked.agg(["size","mean"])
    weights = tab["size"].unstack()
    weights = weights / weights.sum()
    rates = tab["mean"].unstack()
    if rates.isna().any().any():
        raise ValueError("Combine sparse buckets before standardizing.")
    effect = (weights.b-weights.a)*(rates.a+rates.b)/2
    within = (rates.b-rates.a)*(weights.a+weights.b)/2
    return pd.DataFrame(dict(a_share=weights.a,b_share=weights.b,a_ctr=rates.a,b_ctr=rates.b,
                             mix_pp=100*effect, within_pp=100*within))


def gap_ci(frame):
    parts = [frame.loc[frame.grp==g,"clicked"] for g in ("a","b")]
    gap = parts[1].mean() - parts[0].mean()
    se = np.sqrt(sum(v.var()/len(v) for v in parts))
    return [round(100*float(z),4) for z in (gap, gap-1.96*se, gap+1.96*se)]


def chart(daily, groups, dest):
    fig, (trend, audit) = plt.subplots(1,2,figsize=(11,4.15), gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(wspace=.53)
    for key, color, off in [("a",TEAL,-.17),("b",RUST,.17)]:
        s = daily.xs(key,level="grp")
        trend.plot([x[-2:] for x in s.index],100*s.clicked,marker="o",lw=2.5,color=color,label=f"Group {key.upper()}")
        for i, name in enumerate(["engaged","first_window","within10","clicked"]):
            v = 100*groups.loc[key,name]
            audit.barh(i+off,v,height=.3,color=color)
            audit.text(v+1.3, i+off, f"{v:.1f}",va="center",fontsize=9)
    trend.set(xlabel="March 2016 (UTC)   /   08 is partial",ylabel="Sessions with a click (%)",ylim=(0,85))
    trend.legend(frameon=False,loc="center",ncol=2)
    trend.set_title("Daily search sessions",loc="left",pad=12)
    trend.grid(axis="y",alpha=.15)
    audit.set(yticks=range(4),yticklabels=["30s ping","First query window","First 10 min","Any visit"],xlim=(0,82),
              xlabel="Share of search sessions (%)")
    audit.set_title("Changing the definition",loc="left",pad=12)
    finish(fig,dest)


def run():
    out = output("search")
    x = pd.read_csv(source("events_log.csv.gz"))
    frame = sessions(x)
    daily = metrics(frame,["day","grp"])
    groups = metrics(frame,["grp"])
    parts = decomposition(frame)
    audit = x[x.action=="visitPage"].groupby("group").result_position.agg(["size","count"])
    audit["missing_rank_rate"] = 1 - audit["count"] / audit["size"]
    for name,table in [("daily",daily),("groups",groups),("by_first_results",parts),("click_logging",audit)]:
        table.to_csv(out/f"{name}.csv")
    observed = gap_ci(frame)
    if abs(parts.mix_pp.sum()+parts.within_pp.sum()-observed[0]) > .0001:
        raise AssertionError("Decomposition does not close.")
    chart(daily,groups,out/"search.svg")
    save_json(dict(events=len(x),duplicates=int(x.uuid.duplicated().sum()),all_sessions=x.session_id.nunique(),
                   search_sessions=len(frame),orphan_sessions=x.session_id.nunique()-len(frame),
                   searches=int(frame.searches.sum()),overall_ctr=frame.clicked.mean(),
                   query_zero_rate=frame.zeros.sum()/frame.searches.sum(),gap_b_minus_a_pp=observed,
                   mix_pp=parts.mix_pp.sum(),within_pp=parts.within_pp.sum(),
                   complete_days_pp=gap_ci(frame[frame.day<frame.day.max()]),
                   single_query_pp=gap_ci(frame[frame.searches==1])),out/"summary.json")
