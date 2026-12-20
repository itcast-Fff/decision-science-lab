"""Two towers from historical positive tags and static video metadata."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from cpu_lab import batches, kuai_files

COLUMNS = ["user_id","video_id","date","time_ms","long_view","is_click","tab","is_rand"]


def read():
    standard, random, meta = kuai_files()
    history = pd.read_csv(standard, usecols=COLUMNS)
    events = pd.read_csv(random, usecols=COLUMNS)
    video = pd.read_csv(meta).sort_values("video_id").reset_index(drop=True)
    assert np.array_equal(video.video_id, np.arange(len(video)))
    assert history.date.max() < events.date.min() and events.is_rand.eq(1).all()
    assert video.upload_dt.dropna().max() < "2022-04-22"
    h = history[history.tab==1].copy()
    e = events[events.tab==1].sort_values("time_ms").reset_index(drop=True)
    parts = []
    for lo,hi in [(422,429),(429,502),(502,505),(505,509)]:
        subset = e[(e.date >= 20220000+lo) & (e.date < 20220000+hi)]
        parts.append(subset.drop_duplicates(["user_id","video_id"]).reset_index(drop=True))
    audit = {"standard_rows":len(history), "random_rows":len(events),
             "history":len(h), "random_tab1":len(e), "unique_in_windows":[len(x) for x in parts]}
    return h, parts, video, audit


def counts(idx, size, y=None):
    return np.bincount(idx, weights=y, minlength=size).astype("float32")


def smooth(idx, y, size, strength):
    return (counts(idx, size, y)+strength*y.mean())/(counts(idx, size)+strength)


def representations(h, early, video):
    # IDs are anonymous contiguous codes specified by the Pure data release.
    n, m = 27285, len(video)
    tag, _ = pd.factorize(video.tag.fillna("unknown").str.split(",").str[0], sort=True)
    k = tag.max()+1
    length = np.log1p(video.video_duration.fillna(0).to_numpy()/1000)
    u, v = h.user_id.to_numpy(), h.video_id.to_numpy()
    uv = u*k+tag[v]
    y = h.long_view.to_numpy(dtype="float32")
    pos = counts(uv,n*k,y).reshape(n,k)
    impressions = counts(uv,n*k).reshape(n,k)
    preference = np.sqrt(pos/(1+pos.sum(1,keepdims=True)))
    long_rate = smooth(u,y,n,8)
    click_rate = smooth(u,h.is_click.to_numpy(dtype="float32"),n,8)
    count = counts(u,n)
    length_avg = (counts(u,n,y*length[v])+3*length.mean())/(3+pos.sum(1))
    # Fixed pre-experiment profile is shared by both stages.
    ux = np.column_stack([preference, long_rate, click_rate, np.log1p(count)/5, length_avg/5])
    vx = np.column_stack([np.eye(k)[tag],length/5, length==0])
    users, items = torch.tensor(ux,dtype=torch.float32),torch.tensor(vx,dtype=torch.float32)
    i = early.video_id.to_numpy()
    history = dict(tag=tag, length=length, count=count, rate=long_rate, ctr=click_rate,
                   mean_duration=length_avg, exposure=impressions, positives=pos,
                   random_count=counts(i,m), item_rate=smooth(i,early.long_view.to_numpy(),m,24),
                   item_click=smooth(i,early.is_click.to_numpy(),m,24),
                   standard=smooth(v,y,m,24), popularity=counts(v,m,y))
    return users,items,history


class DualEncoder(nn.Module):
    """Shared encoders with distinct click and long-view dot products."""
    def __init__(self, user_dim, video_dim, n_items):
        super().__init__()
        def tower(d):
            return nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,48))
        self.user = tower(user_dim)
        self.video = tower(video_dim)
        self.residual = nn.Embedding(n_items,48)
        nn.init.zeros_(self.residual.weight)
        self.bias = nn.Parameter(torch.tensor([-2.4,-1.6]))

    def forward(self, users, videos, ids):
        u = self.user(users).reshape(-1,2,24)
        v = (self.video(videos)+self.residual(ids)).reshape(-1,2,24)
        return (u*v).sum(-1)+self.bias


def train(early, users, videos):
    model = DualEncoder(users.size(1),videos.size(1),len(videos))
    optim = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.02)
    u = torch.tensor(early.user_id.to_numpy())
    v = torch.tensor(early.video_id.to_numpy())
    targets = torch.tensor(early[["long_view","is_click"]].values,dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(5):
        for b in batches(len(u)):
            logits = model(users[u[b]],videos[v[b]],v[b])
            loss = (loss_fn(logits,targets[b])*torch.tensor([1.,.35])).sum(1).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    with torch.no_grad():
        user_emb = model.user(users).reshape(-1,2,24).numpy()
        video_emb = (model.video(videos)+model.residual.weight).reshape(-1,2,24).numpy()
    return user_emb,video_emb,model.bias.detach().numpy()


def features(frame, tables, embeddings):
    u,v = frame.user_id.to_numpy(),frame.video_id.to_numpy()
    t = tables["tag"][v]
    width = tables["length"][v]
    nt = tables["exposure"][u,t]
    pt = tables["positives"][u,t]
    user,item,bias = embeddings
    logits = np.einsum("ijk,ijk->ij",user[u],item[v])+bias
    return pd.DataFrame(dict(tower=logits[:,0],aux_click=logits[:,1],
        user_n=tables["count"][u],user_rate=tables["rate"][u],user_ctr=tables["ctr"][u],
        duration=width,length_delta=np.abs(width-tables["mean_duration"][u]),
        tag_seen=nt,tag_positive=pt,tag_rate=(pt+3*tables["rate"][u])/(nt+3),
        random_n=tables["random_count"][v],random_rate=tables["item_rate"][v],
        random_click=tables["item_click"][v],standard_rate=tables["standard"][v]))
