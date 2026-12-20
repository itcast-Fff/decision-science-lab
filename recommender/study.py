"""Fit on disjoint time blocks, tune diversity on validation only, audit on held-out users' pools."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from common import DATA, TEAL, INK, RUST, GREY, finish, output, plt, save_json
from cpu_lab import SEED, THREADS, ci, configure
from .evaluation import panel, evaluate, summary
from .model import read, representations, train, features

PENALTIES = (0.,.002,.005,.01,.02,.04,.08)


def fit_ranker(x,y):
    return LGBMClassifier(n_estimators=110, learning_rate=.05, num_leaves=19,
        min_child_samples=240, n_jobs=THREADS, deterministic=True,force_col_wise=True,
        random_state=SEED,verbosity=-1).fit(x,y)


def choose(grid):
    plain = grid.loc[grid.penalty.eq(0),"ndcg5"].iloc[0]
    return float(grid[grid.ndcg5>=plain-.002].sort_values(
        ["unique_tags","ndcg5"], ascending=False).iloc[0].penalty)


def chart(table,grid,path):
    fig,(left,right) = plt.subplots(1,2,figsize=(10.6,3.95),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(wspace=.43)
    labels = ["Popularity","Smoothed item","Two towers","Two stages","Diversity policy"]
    vals = table.set_index("method").loc[["popular","random_prior","dual","rank","diverse"],"ndcg5"]
    left.barh(labels,vals,color=[GREY,GREY,INK,TEAL,RUST],height=.61)
    for i,v in enumerate(vals):
        left.text(v+.008,i,f"{v:.3f}",va="center",fontsize=9)
    left.set(xlim=(0,vals.max()*1.27),xlabel="NDCG@5  /  positive pools")
    left.set_title("Held-out random exposures",loc="left",pad=12)
    right.plot(grid.unique_tags,grid.ndcg5,'o-',color=TEAL)
    chosen = grid[grid.penalty.eq(choose(grid))].iloc[0]
    right.scatter([chosen.unique_tags],[chosen.ndcg5],s=100,color=RUST,zorder=4,label="Selected")
    right.set(xlabel="Distinct primary tags in top 5",ylabel="NDCG@5")
    right.set_title("Validation trade-off",loc="left",pad=12)
    right.legend(frameon=False)
    for a in (left,right):
        a.grid(axis="x",alpha=.14)
    finish(fig,path)


def run():
    configure()
    out = output("recommender")
    h,(early,late,valid,test),video,audit = read()
    u,v,tables = representations(h,early,video)
    emb = train(early,u,v)
    x = features(late,tables,emb)
    clean = x.columns.difference(["tower","aux_click"]).tolist()
    ranker = fit_ranker(x,late.long_view)
    ablation = fit_ranker(x[clean],late.long_view)
    va,te = panel(valid),panel(test)
    xv = features(va,tables,emb)
    pv = ranker.predict_proba(xv)[:,1]
    val = pd.DataFrame([dict(penalty=z,**summary(evaluate(va,tables,xv.tower.to_numpy(),pv,10,z)))
                        for z in PENALTIES])
    val.to_csv(out/"validation.csv",index=False)
    penalty = choose(val)
    xt = features(te,tables,emb)
    prob = ranker.predict_proba(xt)[:,1]
    base = ablation.predict_proba(xt[clean])[:,1]
    tower = xt.tower.to_numpy()
    ids = te.video_id.to_numpy()
    rules = dict(popular=(tables["popularity"][ids],),standard_prior=(xt.standard_rate.to_numpy(),),
        random_prior=(xt.random_rate.to_numpy(),),dual=(tower,),prior_rank=(xt.random_rate.to_numpy(),base),
        no_tower_features=(tower,base),rank=(tower,prob),diverse=(tower,prob,10,penalty))
    runs = {k:evaluate(te,tables,*rule) for k,rule in rules.items()}
    table = pd.DataFrame([dict(method=k,**summary(res)) for k,res in runs.items()])
    table.to_csv(out/"policies.csv",index=False)
    splits = []
    for k,res in runs.items():
        for lo,hi in [(0,5),(5,20),(20,np.inf)]:
            sub = res[(res.history>=lo)&(res.history<hi)]
            splits.append(dict(method=k,min_history=lo,**summary(sub)))
    pd.DataFrame(splits).to_csv(out/"segments.csv",index=False)
    pd.DataFrame([dict(pool_size=d,**summary(evaluate(te,tables,tower,prob,d))) for d in (5,10,15)]
                 ).to_csv(out/"shortlist.csv",index=False)
    contrasts = {}
    for k,j in [("dual","random_prior"),("rank","dual"),("rank","prior_rank"),
                ("rank","no_tower_features"),("diverse","rank"),("diverse","random_prior")]:
        contrasts[k+"-minus-"+j] = {metric:ci((runs[k][metric]-runs[j][metric]).dropna())
                                  for metric in ("ndcg5","long5","unique_tags")}
    chart(table,val,out/"ranking.svg")
    # Local-only arrays enable full-catalog serving without putting any embeddings in git.
    np.savez_compressed(DATA/"rec_vectors.npz",user=emb[0][:,0],video=emb[1][:,0],
                        bias=emb[2][0],tag=tables["tag"])
    save_json(dict(audit=audit,validation_events=len(va),test_events=len(te),
        all_test_users=int(test.user_id.nunique()),test_users=len(runs["rank"]),
        chosen_penalty=penalty,contrasts=contrasts),out/"summary.json")
    print(table.round(4).to_string(index=False))
