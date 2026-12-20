"""SASRec next-item training with tied item and tag features, CPU-sized."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LENGTH = 24


def histories(events, users, length=LENGTH):
    # A single, reproducible representative for ties. No transition within a timestamp.
    x = events[events.is_click == 1].sort_values(["user_id", "time_ms", "video_id"])
    unique = x.drop_duplicates(["user_id", "time_ms"], keep="first")
    hist = unique.groupby("user_id", sort=False).tail(length)
    seq = np.zeros((users, length), dtype="int64")
    pos = hist.groupby("user_id", sort=False).cumcount()
    seq[hist.user_id, pos] = hist.video_id + 1
    return torch.from_numpy(seq), dict(
        clicks=len(x),
        tied_removed=len(x) - len(unique),
        users=int(hist.user_id.nunique()),
        transitions=int(len(hist) - hist.user_id.nunique()),
    )


class SASRec(nn.Module):
    def __init__(self, tags, position=True, dim=16, length=LENGTH):
        super().__init__()
        self.register_buffer("tag_id", torch.tensor(np.r_[0, tags + 1], dtype=torch.long))
        self.register_buffer("mask", torch.ones(length, length, dtype=torch.bool).triu(1))
        self.item = nn.Embedding(len(tags) + 1, dim, padding_idx=0)
        self.tag = nn.Embedding(int(tags.max()) + 2, dim, padding_idx=0)
        self.pos = nn.Embedding(length, dim)
        self.position = position
        for table in (self.item, self.tag, self.pos):
            nn.init.normal_(table.weight, std=0.05)
        with torch.no_grad():
            self.item.weight[0].zero_()
            self.tag.weight[0].zero_()
        self.attn = nn.MultiheadAttention(dim, 2, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.final = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, dim))

    def tokens(self, ids):
        return self.item(ids) + self.tag(self.tag_id[ids])

    def forward(self, seq):
        # Right padding means a valid query cannot attend to padding.
        x = self.tokens(seq)
        if self.position:
            x = x + self.pos.weight[: seq.size(1)]
        h = self.norm1(x)
        a, _ = self.attn(
            h, h, h, attn_mask=self.mask[: seq.size(1), : seq.size(1)], need_weights=False
        )
        x = x + a
        return self.final(x + self.ff(self.norm2(x))) * seq.ne(0).unsqueeze(-1)


def fit(seq, tags, seed, position=True, epochs=5):
    torch.manual_seed(seed)
    model = SASRec(tags, position)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.001)
    rng = torch.Generator().manual_seed(seed)
    train = seq[seq[:, 1] > 0]
    for _ in range(epochs):
        for indices in torch.randperm(len(train), generator=rng).split(512):
            batch = train[indices]
            target = batch[:, 1:]
            keep = target > 0
            state = model(batch[:, :-1])[keep]
            positive = target[keep].unsqueeze(1)
            neg = torch.randint(1, len(tags), (len(positive), 5), generator=rng)
            neg = neg + (neg >= positive).long()
            label_emb = model.tokens(torch.cat([positive, neg], 1))
            logits = (label_emb * state[:, None]).sum(-1)
            loss = F.softplus(-logits[:, 0]).mean() + F.softplus(logits[:, 1:]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        chunks = []
        for x in seq.split(1024):
            last = (x.ne(0).sum(1) - 1).clamp_min(0)
            chunks.append(model(x)[torch.arange(len(x)), last])
        return torch.cat(chunks).numpy(), model.tokens(torch.arange(1, len(tags) + 1)).numpy()


def dots(pair, index):
    u, i = pair
    return np.einsum("ij,ij->i", u[index[:, 0]], i[index[:, 1]])
