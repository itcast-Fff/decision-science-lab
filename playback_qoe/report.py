
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sources import OUT, ROOT


def figure(tables):
    d = tables["holdout"]
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt":"qoe",
                         "font.family":"DejaVu Sans","text.color":"#122d42",
                         "xtick.color":"#476174","ytick.color":"#476174"})
    fig, axes = plt.subplots(1,2,figsize=(11,4.4))
    fig.subplots_adjust(left=.08,right=.97,top=.71,bottom=.21,wspace=.25)
    fig.text(.035,.892,"Where does the mobile policy lose ground?",weight="bold",size=18)
    fig.text(.035,.804,"Rdos vs RateBased   /   90 matched conditions   /   10 pairs per trace",size=11)
    for ax,key,title,good in zip(axes,["d_mos","mb_pct"],["Opinion score change (points)",
                                     "Video payload change (%)"],[1,-1]):
        y=d[key]
        bars=ax.bar(d.trace,y,color=np.where(y*good>0,"#087e76","#c3502b"),width=.69)
        ax.axhline(0,color="#657987",linewidth=.8)
        ax.set_xticks(d.trace)
        ax.set_xlabel("Network trace",labelpad=6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(y=.22)
        ax.bar_label(bars,fmt="%+.1f",fontsize=9,padding=3)
        ax.set_title(title,fontsize=11,loc="left",fontweight="bold")
        ax.grid(axis="y",alpha=.16)
        ax.set_axisbelow(True)
    fig.text(.036,.034,"Orange = adverse direction.  Laboratory clips, not production traffic.",size=10)
    fig.savefig(OUT/"tradeoff.svg",metadata={"Date":None})
    plt.close(fig)


def render(tables):
    figure(tables)
    data={k:json.loads(tables[k].to_json(orient="records",double_precision=8))
          for k in ("strategies","by_network","triggers","hotspots")}
    html = (ROOT/"view.html.in").read_text(encoding="utf-8")
    (OUT/"dashboard.html").write_text(html.replace("__DATA__",json.dumps(data,separators=(",",":"))),
                                      encoding="utf-8")
