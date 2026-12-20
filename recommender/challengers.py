"""Judge all models on the same frozen top ten. The ideal DCG uses the full pool."""

import numpy as np
import pandas as pd
import torch
from .evaluation import DISCOUNT
from .experts import MultiTask, objective
from .study import fit_ranker
from experiments.shared import log, profile, tensors, write_json

KINDS = ("single", "shared", "common_gate", "mmoe", "cgc", "ple")
STAGES = ("train", "val", "test")


def by_user(rows, denom, probs):
    idx = np.argsort(-probs.reshape(-1, 10), axis=1, kind="stable")[:, :5]
    selected = np.take_along_axis(rows[:, 2].reshape(-1, 10), idx, 1)
    capped = np.r_[0.0, DISCOUNT.cumsum()][np.minimum(denom, 5)]
    return np.column_stack(
        [
            np.where(denom, (selected @ DISCOUNT) / capped.clip(min=1), np.nan),
            selected.mean(1),
            np.where(denom, selected.sum(1) / np.maximum(denom, 1), np.nan),
        ]
    )


def fit_head(x, labels, n, nv, kind, seed, epochs=6):
    torch.manual_seed(seed)
    model = MultiTask(x.shape[1], kind)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed)
    trace = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for b in torch.randperm(n, generator=rng).split(4096):
            opt.zero_grad()
            loss = objective(model(x[b]), labels[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            scores = torch.cat([model(batch) for batch in x[n : n + nv].split(8192)])
            value = float(
                torch.nn.functional.binary_cross_entropy_with_logits(
                    scores[:, 0], labels[n : n + nv, 0]
                )
            )
        trace.append(value)
        if value < best:
            best = value
            chosen = epoch
            state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    with torch.inference_mode():
        runs = [model(part, True) for part in x[n:].split(8192)]
        out = torch.cat([r[0] for r in runs]).sigmoid().numpy()
        diagnostics = {}
        if runs[0][1]:
            gates = [torch.cat([r[1][i] for r in runs])[nv:] for i in (0, 1)]
            for t, g in zip(["long", "click"], gates):
                diagnostics[t + "_entropy"] = float(
                    (-g * g.clamp_min(1e-9).log()).sum(1).mean() / np.log(g.shape[1])
                )
                diagnostics[t + "_mean"] = g.mean(0).tolist()
            if kind in ["mmoe", "common_gate"]:
                diagnostics["gate_tv"] = float(0.5 * (gates[0] - gates[1]).abs().sum(1).mean())
    return out, dict(
        params=profile(model), epoch=chosen, valid=best, curve=trace, gates=diagnostics
    )


def recent_affinity(seq, tags, rows):
    """A position-free, equally fresh control from exactly the same 24 clicks."""
    n_tags = tags.max() + 1
    counts = np.zeros((len(seq), n_tags), dtype="int32")
    users, steps = np.nonzero(seq)
    np.add.at(counts, (users, tags[seq[users, steps] - 1]), 1)
    user, video = rows[:, 0], rows[:, 1]
    return (counts[user, tags[video]] + 0.5) / (counts.sum(1)[user] + 0.5 * n_tags)


def controls(cache, seeds):
    with np.load(cache / "replay.npz") as d:
        cols = np.vstack([d[k + "_x"] for k in STAGES])
        rows = np.vstack([d[k + "_rows"] for k in STAGES])
        affinity = recent_affinity(d["seq"], d["tags"], rows)
        n = len(d["train_x"])
    for seed in seeds:
        sas = np.load(cache / f"sas_{seed}_1.npy")
        for label, extra in [("recent", [affinity]), ("both", [affinity, sas])]:
            frame = pd.DataFrame(np.column_stack([cols, *extra]))
            clf = fit_ranker(frame.iloc[:n], rows[:n, 2])
            p = clf.predict_proba(frame.iloc[n:])[:, 1]
            np.save(cache / f"rec_{label}_{seed}.npy", p)


def fit_all(cache, seeds):
    controls(cache, seeds)
    with np.load(cache / "replay.npz") as d:
        cols = np.vstack([d[k + "_x"] for k in STAGES])
        y = torch.tensor(np.vstack([d[k + "_rows"][:, 2:] for k in STAGES]), dtype=torch.float32)
        n, nv = len(d["train_x"]), len(d["val_x"])
    for seed in seeds:
        log(f"Rec sequence ablations / {seed}")
        sas = np.load(cache / f"sas_{seed}_1.npy")
        no_pos = np.load(cache / f"sas_{seed}_0.npy")
        for label, seq in [("sas", sas), ("no_pos", no_pos)]:
            frame = pd.DataFrame(np.column_stack([cols, seq]))
            clf = fit_ranker(frame.iloc[:n], y[:n, 0].numpy())
            p = clf.predict_proba(frame.iloc[n:])[:, 1]
            np.save(cache / f"rec_{label}_{seed}.npy", p)
        for kind in KINDS:
            log(f"Rec {kind} / {seed}")
            x = tensors(np.column_stack([cols, sas]).astype("float32"), n)
            out, meta = fit_head(x, y, n, nv, kind, seed)
            key = f"rec_{kind}_{seed}"
            np.save(cache / (key + ".npy"), out)
            write_json(cache / (key + ".json"), meta)
