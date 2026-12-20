"""Ranking replay inside each user's logged, randomly exposed pool."""
import numpy as np
import pandas as pd

K = 5
DISCOUNT = 1/np.log2(np.arange(2,K+2))


def panel(frame, minimum=15):
    size = frame.groupby('user_id').video_id.transform("size")
    return frame[size>=minimum].sort_values(["user_id","video_id"]).reset_index(drop=True)


def top(user, score, depth):
    # Stable within-user tie break by ascending video ID from panel().
    order = np.lexsort((-score,user))
    _,start = np.unique(user[order], return_index=True)
    return order[start[:,None] + np.arange(depth)]


def rerank(scores, tags, penalty):
    """Greedy long-view probability minus penalty times prior same-tag picks."""
    work = scores.copy()
    rows = np.arange(len(work))
    found = []
    for _ in range(K):
        j = work.argmax(1)
        found.append(j)
        work -= penalty*(tags==tags[rows,j,None])
        work[rows,j] = -np.inf
    return np.column_stack(found)


def evaluate(panel, tables, retrieval, score=None, depth=10, penalty=0):
    user, vid = panel.user_id.to_numpy(),panel.video_id.to_numpy()
    y = panel.long_view.to_numpy()
    pool = top(user, retrieval, depth)
    tags = tables['tag'][vid[pool]]
    chosen = pool[:,:K] if score is None else np.take_along_axis(
        pool,rerank(score[pool], tags, penalty),axis=1)
    start = np.flatnonzero(np.r_[True,user[1:]!=user[:-1]])
    npos = np.add.reduceat(y, start)
    hit = y[chosen]
    rec = y[pool].sum(1)
    denom = np.r_[0, np.cumsum(DISCOUNT)][np.minimum(npos,K)]
    uniq = 1+np.count_nonzero(np.diff(np.sort(tables['tag'][vid[chosen]],axis=1),axis=1),axis=1)
    idx = user[start]
    return pd.DataFrame(dict(user=idx,history=tables['count'][idx], positives=npos,
        recall_pool=np.where(npos,rec/np.maximum(1,npos),np.nan),
        recall5=np.where(npos,hit.sum(1)/np.maximum(1,npos),np.nan),
        ndcg5=np.where(npos,(hit@DISCOUNT)/np.maximum(1,denom),np.nan),
        long5=hit.mean(1),unique_tags=uniq, click5=panel.is_click.to_numpy()[chosen].mean(1)))


def summary(result):
    keys = ["recall_pool","recall5","ndcg5","long5","click5","unique_tags"]
    return dict(users=len(result),users_positive=int((result.positives>0).sum()),
                **{k:float(result[k].mean()) for k in keys})
