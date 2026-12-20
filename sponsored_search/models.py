"""Shared categorical embeddings for the FM and deep branches."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from cpu_lab import SEED, THREADS, batches

FIELDS = ["item","shop","brand","category","query","hour","page","price","sales","shop_star"]


def encode(train, other):
    """Unseen and infrequent IDs use a field-specific fallback."""
    cols, offset = [], 0
    for key in FIELDS:
        freq = train[key].value_counts()
        vocab = pd.Index(freq[freq>=5].index)
        vals = pd.concat([train[key], other[key]],ignore_index=True)
        cols.append(vocab.get_indexer(vals)+1+offset)
        offset += len(vocab)+1
    return torch.from_numpy(np.column_stack(cols)).long(), offset


def numeric(train, other, cols):
    def convert(df):
        a = df[cols].to_numpy(dtype="float32",copy=True)
        for i,name in enumerate(cols):
            if name.endswith("_past") or name=="gap":
                a[:,i] = np.log1p(a[:,i].clip(min=0))
        return a
    x = convert(train)
    scaler = StandardScaler().fit(x)
    z = scaler.transform(np.concatenate([x,convert(other)]))
    return torch.from_numpy(z.clip(-5,5))


class DeepFM(nn.Module):
    def __init__(self, size, fields, dense, prior, dim=8):
        super().__init__()
        self.emb = nn.Embedding(size,dim)
        self.linear = nn.Embedding(size,1)
        nn.init.normal_(self.emb.weight,std=.015)
        nn.init.zeros_(self.linear.weight)
        self.deep = nn.Sequential(nn.Linear(fields*dim+dense,64),nn.ReLU(),nn.Dropout(.15),
                                  nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
        self.bias = nn.Parameter(torch.tensor(float(np.log(prior/(1-prior)))))

    @staticmethod
    def interaction(v):
        return .5*(v.sum(1).square()-v.square().sum(1)).sum(1)

    def forward(self, ids, x):
        v = self.emb(ids)
        shared = torch.cat([v.flatten(1),x],dim=1)
        return (self.bias + self.linear(ids).sum((1,2)) + self.interaction(v)
                + self.deep(shared).flatten())


def deepfm(train, other, cols):
    ids, size = encode(train,other)
    dense = numeric(train,other,cols)
    y = torch.tensor(train.trade.to_numpy(),dtype=torch.float32)
    model = DeepFM(size,ids.size(1),len(cols),float(y.mean()))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(3):
        for batch in batches(len(y),2048):
            optimizer.zero_grad()
            error = loss(model(ids[batch],dense[batch]),y[batch])
            error.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(ids[b],dense[b]))
                          for b in torch.arange(len(y),len(ids)).split(8192)]).numpy()


def trees(train, other, cols):
    clf = LGBMClassifier(n_estimators=125,num_leaves=15,min_child_samples=250,
                         learning_rate=.05,reg_lambda=5,n_jobs=THREADS,verbosity=-1,
                         deterministic=True,force_col_wise=True,random_state=SEED)
    clf.fit(train[cols],train.trade)
    return clf.predict_proba(other[cols])[:,1], clf.booster_
