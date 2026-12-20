"""CPU DIN for conversion conditional on a click. History uses strict event time."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .features import BASE, MATCH, engineer, parse
from .models import numeric, trees, deepfm, FIELDS, encode
from .evaluation import nll
from cpu_lab import configure
from experiments.shared import log, profile, write_json

LENGTH = 10
KINDS = ("static", "mean", "agnostic", "din2", "din")


def previous(frame, length=LENGTH):
    """Original-row indices + 1. Zero is padding. Within-second clicks cannot see each other."""
    users = frame.user.to_numpy()
    ts = frame.ts.to_numpy()
    order = np.lexsort((frame.context.to_numpy(), ts, users))
    u, t = users[order], ts[order]
    first = np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])]
    stop = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    ix = stop[:, None] - np.arange(1, length + 1)
    valid = (ix >= 0) & (u[ix.clip(min=0)] == u[:, None])
    hist = np.zeros((len(order), length), dtype=np.int32)
    hist[order] = np.where(valid, order[ix.clip(min=0)] + 1, 0)
    return hist


def sequence_features(frame, hist):
    """Low-cost challenger: scan only ten previous clicks, never conversion outcomes."""
    ix = (hist - 1).clip(min=0)
    ts = frame.ts.values
    dt = ts[:, None] - ts[ix]
    mask = hist > 0
    recent = mask & (dt <= 1800)
    z = {"active_30m": recent.sum(1)}
    for key in ["item", "shop", "query", "category", "brand"]:
        a = frame[key].values
        same = mask & (a[:, None] == a[ix])
        z[key + "_recent"] = (same & recent).sum(1)
        z[key + "_seconds"] = np.where(same, dt, 10**7).min(1)
    price = frame.price.values
    z["price_delta"] = np.where(mask[:, 0], price - price[ix[:, 0]], 0)
    return pd.DataFrame(z)


def prepare(cache):
    configure()
    frame, hist, rates = engineer(parse())
    n = int((frame.day <= 21).sum())
    cols = BASE + MATCH + hist + rates
    prior = previous(frame)
    extra = sequence_features(frame, prior)
    tr, other = frame.iloc[:n], frame.iloc[n:]
    ids, size = encode(tr, other)
    numeric_x = numeric(tr, other, cols)
    tree, _ = trees(tr, other, cols)
    new = pd.concat([frame, extra], axis=1)
    enriched, _ = trees(new.iloc[:n], new.iloc[n:], cols + extra.columns.tolist())
    configure()
    fm = deepfm(tr, other, cols)
    audit = dict(
        rows=len(frame),
        users=frame.user.nunique(),
        train=n,
        fields=len(FIELDS),
        length=LENGTH,
        extra=extra.columns.tolist(),
    )
    np.savez(
        cache / "clicks.npz",
        prior=prior,
        ids=ids.numpy().astype("int32"),
        size=size,
        x=numeric_x.numpy(),
        y=frame.trade.values.astype("float32"),
        day=frame.day.values,
        user=frame.user.values,
        tree=tree,
        tree_seq=enriched,
        deepfm=fm,
    )
    write_json(cache / "clicks.json", audit)


class DIN(nn.Module):
    def __init__(self, size, dense_dim, kind, prior, dim=4):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(size, dim, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=0.025)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        self.activation = nn.Sequential(nn.Linear(4 * dim, 12), nn.PReLU(), nn.Linear(12, 1))
        # Reserve the same input slots in all arms.
        self.mlp = nn.Sequential(
            nn.Linear(dim * len(FIELDS) + dense_dim + dim * 2, 48),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.constant_(self.mlp[-1].bias, float(np.log(prior / (1 - prior))))

    def pool(self, q, h, mask):
        if self.kind == "mean":
            return (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        q = q[:, None, :].expand_as(h)
        if self.kind == "agnostic":
            q = torch.zeros_like(h)
        a = self.activation(torch.cat([q, h, q - h, q * h], -1)).squeeze(-1)
        return (h * (a * mask).unsqueeze(-1)).sum(1)

    def forward(self, ids, x, prior, lookup):
        fields = self.emb(ids)
        # First four fields are item, shop, brand and category.
        q = fields[:, :4].sum(1)
        if self.kind == "static":
            z = q.new_zeros(q.shape)
        else:
            prior = prior[:, :2] if self.kind == "din2" else prior
            h = self.emb(lookup[prior]).sum(2)
            z = self.pool(q, h, prior.ne(0))
        return self.mlp(torch.cat([x, fields.flatten(1), z, z * q], 1)).flatten()


def train(d, kind, seed, epochs=4):
    torch.manual_seed(seed)
    ids = torch.from_numpy(d["ids"]).long() + 1
    table = F.pad(ids[:, :4], (0, 0, 1, 0))
    x, y, hist = [torch.from_numpy(d[k]) for k in ("x", "y", "prior")]
    n = int((d["day"] <= 21).sum())
    nv = int((d["day"] == 22).sum())
    model = DIN(int(d["size"]) + 1, x.size(1), kind, float(y[:n].mean()))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.015)
    rng = torch.Generator().manual_seed(seed)
    best = float("inf")
    trace = []

    def predict(a, b):
        model.eval()
        with torch.inference_mode():
            return torch.cat(
                [
                    model(ids[i], x[i], hist[i], table).sigmoid()
                    for i in torch.arange(a, b).split(8192)
                ]
            ).numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        for b in torch.randperm(n, generator=rng).split(4096):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(ids[b], x[b], hist[b], table), y[b])
            loss.backward()
            opt.step()
        valid = predict(n, n + nv)
        value = float(nll(y[n : n + nv].numpy(), valid).mean())
        trace.append(value)
        if value < best:
            best = value
            best_epoch = epoch
            state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    return predict(n, len(ids)), dict(
        params=profile(model), epoch=best_epoch, valid=best, curve=trace
    )


def fit_all(cache, seeds):
    with np.load(cache / "clicks.npz") as dump:
        d = dict(dump)
    for seed in seeds:
        for kind in KINDS:
            log(f"Ads {kind} / {seed}")
            scores, meta = train(d, kind, seed)
            name = f"ads_{kind}_{seed}"
            np.save(cache / (name + ".npy"), scores)
            write_json(cache / (name + ".json"), meta)
