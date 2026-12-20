import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from cpu_lab import SEED


def nll(y,p):
    p = np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7)
    return -y*np.log(p)-(1-y)*np.log1p(-p)


def blend_weight(y, tree, net):
    trials = []
    for w in np.linspace(0,1,11):
        trials.append({"deep_weight":w,"logloss":nll(y,(1-w)*tree+w*net).mean()})
    grid = pd.DataFrame(trials)
    return float(grid.loc[grid.logloss.idxmin(),"deep_weight"]),grid


def calibrate(p, y, future):
    def x(z):
        return logit(np.clip(z,1e-7,1-1e-7)).reshape(-1,1)
    reg = LogisticRegression(C=1e4,tol=1e-9).fit(x(p),y)
    return reg.predict_proba(x(future))[:,1],float(reg.coef_[0,0]),float(reg.intercept_[0])


def reliability(y,p):
    bins = pd.qcut(p,10,labels=False,duplicates='drop') if np.ptp(p)>0 else np.zeros(len(y))
    d = pd.DataFrame(dict(bin=bins,label=y,p=p))
    return d.groupby('bin').agg(n=('label','size'),expected=('p','mean'),actual=('label','mean')).reset_index()


def metrics(y,p):
    tab = reliability(y,p)
    ece = np.average(abs(tab.expected-tab.actual),weights=tab.n)
    # Fractional tie handling at the 10% boundary.
    k = len(y)//10
    edge = np.partition(p,-k)[-k]
    strict = p>edge
    lift = (y[strict].sum()+(k-strict.sum())*y[p==edge].mean())/k/y.mean()
    return dict(n=len(y),trades=int(y.sum()),auc=roc_auc_score(y,p),ap=average_precision_score(y,p),
        logloss=nll(y,p).mean(),brier=np.mean((y-p)**2),mean_prediction=p.mean(),
        actual=y.mean(),expected_over_actual=p.mean()/y.mean(),ece10=ece,top10_lift=lift)


def clustered_delta(users, diff):
    """Resample users as whole blocks. Estimand is mean log loss per click."""
    idx = pd.factorize(users)[0]
    total = np.bincount(idx,weights=diff)
    n = np.bincount(idx)
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(1000):
        selected = rng.integers(0,len(n),size=len(n))
        means.append(total[selected].sum()/n[selected].sum())
    return [float(np.mean(diff)),*np.quantile(means,[.025,.975]).tolist()]
