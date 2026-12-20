"""Single-task and multi-task heads over identical inputs."""

import torch
from torch import nn
from torch.nn import functional as F


def expert(d, h):
    return nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())


class CGC(nn.Module):
    """Each task sees its own and shared experts. Intermediate shared gates see all."""

    def __init__(self, d, h, last=False):
        super().__init__()
        self.last = last
        self.groups = nn.ModuleList(
            nn.ModuleList([expert(d, h) for _ in range(2)]) for _ in range(3)
        )
        self.gates = nn.ModuleList([nn.Linear(d, 4), nn.Linear(d, 4)])
        if not last:
            self.gates.append(nn.Linear(d, 6))

    def forward(self, streams):
        outputs = [torch.stack([m(x) for m in group], 1) for group, x in zip(self.groups, streams)]
        routes = [torch.cat([outputs[t], outputs[2]], 1) for t in range(2)]
        if not self.last:
            routes.append(torch.cat(outputs, 1))
        weights = [gate(x).softmax(-1) for gate, x in zip(self.gates, streams)]
        return [(w.unsqueeze(-1) * z).sum(1) for w, z in zip(weights, routes)], weights


class MultiTask(nn.Module):
    def __init__(self, d, kind, h=16):
        super().__init__()
        self.kind = kind
        if kind in ("single", "shared"):
            self.body = expert(d, 48)
            h = 48
        elif kind in ("mmoe", "common_gate"):
            self.experts = nn.ModuleList(expert(d, 24) for _ in range(4))
            self.gates = nn.ModuleList(nn.Linear(d, 4) for _ in range(2))
            h = 24
        elif kind in ("ple", "cgc"):
            self.first = CGC(d, h, last=kind == "cgc")
            self.second = CGC(h, h, last=True) if kind == "ple" else None
        else:
            raise ValueError(kind)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(h, 12), nn.SiLU(), nn.Linear(12, 1))
            for _ in range(1 if kind == "single" else 2)
        )

    def forward(self, x, return_gates=False):
        gates = []
        if self.kind in ("single", "shared"):
            streams = [self.body(x)] * 2
        elif self.kind in ("mmoe", "common_gate"):
            experts = torch.stack([m(x) for m in self.experts], 1)
            gates = [g(x).softmax(-1) for g in self.gates]
            if self.kind == "common_gate":
                gates = [gates[0], gates[0]]
            streams = [(w.unsqueeze(-1) * experts).sum(1) for w in gates]
        else:
            streams, gates = self.first([x, x, x])
            if self.second is not None:
                streams, gates = self.second(streams)
        logits = torch.cat([head(z) for head, z in zip(self.heads, streams)], 1)
        return (logits, gates) if return_gates else logits


def objective(logits, labels):
    loss = F.binary_cross_entropy_with_logits(
        logits, labels[:, : logits.size(1)], reduction="none"
    ).mean(0)
    return loss[0] + (0.35 * loss[1] if len(loss) > 1 else 0.0)
