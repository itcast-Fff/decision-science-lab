"""Time-separated fitting, weight selection, calibration and blind-date scoring."""
import json
import numpy as np
import pandas as pd
from common import DATA,TEAL,INK,GREY,RUST,finish,output,plt,save_json
from cpu_lab import configure
from .features import parse,engineer,BASE,MATCH
from .models import trees,deepfm
from .evaluation import nll,metrics,blend_weight,clustered_delta,reliability,calibrate


def chart(table,curve,path):
    fig,(a,b) = plt.subplots(1,2,figsize=(10.6,4.05))
    fig.subplots_adjust(wspace=.41)
    colors = [GREY,GREY,INK,TEAL,RUST,INK,TEAL]
    labels = ["Base","Intent","History","Mature CVR","DeepFM","Mixture","Calibrated"]
    vals = table.logloss.to_numpy()[1:]
    a.barh(labels,vals,color=colors,height=.6)
    a.invert_yaxis()
    a.set_xlim(0.99*min(vals),max(vals)+.0021)
    a.tick_params(axis='x',labelsize=9)
    for i,v in enumerate(vals):
        a.text(v+.0001,i,f"{v:.5f}",va='center',fontsize=8.5)
    a.set_title("Click log loss  /  lower is better",loc="left",pad=13)
    a.set_xlabel("Truncated scale")
    for name,color in [("mixture",RUST),("calibrated",TEAL)]:
        tab = curve[curve.method==name]
        b.plot(tab.expected*100,tab.actual*100,'o-',ms=4,color=color,label=name.title())
    lim = 105*max(curve.actual.max(),curve.expected.max())
    b.plot([0,lim],[0,lim],ls='--',color=GREY)
    b.set(xlabel="Predicted conversion (%)",ylabel="Observed conversion (%)",xlim=(0,lim),ylim=(0,lim))
    b.set_title("Calibration by score decile",loc="left",pad=13)
    b.legend(frameon=False)
    finish(fig,path)


def experiment(df,hist,rates):
    out = output("sponsored_search")
    train,other = df[df.day<=21],df[df.day>=22].reset_index(drop=True)
    other_day = other.day.to_numpy()
    select,cal,test = (other_day==day for day in [22,23,24])
    labels = other.trade.to_numpy()
    cols = BASE+MATCH+hist+rates
    preds = {"constant":np.full(len(other),train.trade.mean())}
    for name,keys in [("base",BASE),("intent",BASE+MATCH),("history",BASE+MATCH+hist),("mature",cols)]:
        preds[name],booster = trees(train,other,keys)
    preds["deepfm"] = deepfm(train,other,cols)
    w,grid = blend_weight(labels[select],preds["mature"][select],preds["deepfm"][select])
    grid.to_csv(out/"blend.csv",index=False)
    preds["mixture"] = (1-w)*preds["mature"]+w*preds["deepfm"]
    scores = {name:p[test] for name,p in preds.items()}
    scores["calibrated"],slope,intercept = calibrate(preds["mixture"][cal],labels[cal],scores["mixture"])
    # A smaller deployment candidate uses the tree only and the same calibration day.
    tree_score,tslope,tintercept = calibrate(preds["mature"][cal],labels[cal],scores["mature"])
    booster.save_model(str(DATA/"click_tree.txt"))
    config = dict(columns=cols, slope=tslope, intercept=tintercept)
    (DATA/"click_calibration.json").write_text(json.dumps(config))
    # Save a small feature-only batch for local replay, without IDs or the outcome.
    other.loc[test,cols].iloc[:1000].to_csv(DATA/"feature_batch.csv",index=False)
    y = labels[test]
    results = pd.DataFrame([dict(method=name,**metrics(y,p)) for name,p in scores.items()])
    results.to_csv(out/"models.csv",index=False)
    curves = pd.concat([reliability(y,scores[k]).assign(method=k) for k in ["mixture","calibrated"]])
    curves.to_csv(out/"calibration.csv",index=False)
    final = other[test]
    slices = []
    for label,mask in [("query",~final["query"].isin(train["query"])),
                        ("user",~final.user.isin(train.user)),("item",~final.item.isin(train.item))]:
        for flag in (False,True):
            idx = mask.to_numpy()==flag
            for k in ("base","history","mature","mixture","calibrated"):
                if y[idx].sum() and y[idx].mean()<1:
                    slices.append(dict(field=label,unseen=flag,method=k,**metrics(y[idx],scores[k][idx])))
    pd.DataFrame(slices).to_csv(out/"segments.csv",index=False)
    compact = [dict(method=k,**metrics(y,p)) for k,p in
               [("tree_only_calibrated",tree_score),("blend_calibrated",scores["calibrated"])]]
    pd.DataFrame(compact).to_csv(out/"deployment.csv",index=False)
    df.groupby("day").trade.agg(["size","sum","mean"]).to_csv(out/"days.csv")
    paired = {a+"-minus-"+b:clustered_delta(final.user,nll(y,scores[a])-nll(y,scores[b]))
               for a,b in [("intent","base"),("history","intent"),("mature","history"),
                           ("mixture","mature"),("calibrated","mixture"),("calibrated","base")]}
    paired["calibrated-minus-tree_calibrated"] = clustered_delta(
        final.user,nll(y,scores["calibrated"])-nll(y,tree_score))
    chart(results,curves,out/"calibration.svg")
    save_json(dict(rows=len(df),contexts=df.context.nunique(),instances=df.instance.nunique(),
              users=df.user.nunique(),items=df.item.nunique(),train=len(train),
              same_second_groups=int((df.groupby(["user","ts"]).size()>1).sum()),
              deep_weight=w,slope=slope,intercept=intercept,test_users=final.user.nunique(),
              paired_logloss=paired),out/"summary.json")
    print(results.round(6).to_string(index=False))


def run():
    configure()
    experiment(*engineer(parse()))
