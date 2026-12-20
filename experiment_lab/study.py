"""A/B readout, design and A/A calibration on the Hillstrom three-arm trial."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chisquare, norm
from threadpoolctl import threadpool_limits

from common import GREY, RUST, TEAL, finish, plt, source
from lab_utils import DATA, ROOT, SEED, save

OUT = ROOT / "experiment_lab/results"
ARMS = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")
OUTCOMES = ("visit", "conversion", "spend")


def plan(p, delta, alpha=0.05, power=0.8):
    """Equal sample sizes for detecting an absolute change in two proportions."""
    q = p + delta
    if not 0 < p < 1 or not 0 < q < 1 or delta == 0:
        raise ValueError("Specify a nonzero change and two interior probabilities")
    avg = (p + q) / 2
    z = norm.isf(alpha / 2) * np.sqrt(2 * avg * (1 - avg)) + norm.ppf(power) * np.sqrt(
        p * (1 - p) + q * (1 - q)
    )
    return int(np.ceil((z / delta) ** 2))


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return adjusted


def contrast(a, b):
    diff = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = norm.ppf(0.975)
    return dict(
        effect=diff,
        se=se,
        low=diff - z * se,
        high=diff + z * se,
        p=2 * norm.sf(abs(diff) / se) if se else float(diff == 0),
    )


def ratio_values(num, den):
    """Linearize the ratio of arm totals with the arm-specific influence function."""
    if den.mean() <= 0:
        raise ValueError("Ratio denominator is zero")
    r = num.mean() / den.mean()
    return r + (num - r * den) / den.mean()


def adjust(y, x, arm):
    # Estimate common slopes from within-arm deviations, then use the same reference mix.
    xc = x.copy()
    yc = y.copy()
    for name in np.unique(arm):
        m = arm == name
        xc[m] -= xc[m].mean(axis=0)
        yc[m] -= yc[m].mean(axis=0)
    slopes = np.linalg.lstsq(xc, yc, rcond=None)[0]
    return y - (x - x.mean(axis=0)) @ slopes


def readout(d):
    arms = d.segment.to_numpy()
    x = pd.get_dummies(
        d[["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]],
        drop_first=True,
        dtype=float,
    )
    x["history"] = np.log1p(x.history)
    y = d[list(OUTCOMES)].to_numpy(dtype=float)
    results = []
    for method, values in [
        ("raw", y),
        ("history", adjust(y, x[["history"]].to_numpy(), arms)),
        ("cuped", adjust(y, x.to_numpy(dtype=float), arms)),
    ]:
        for arm in ARMS[1:]:
            for k, target in enumerate(OUTCOMES):
                a, b = [values[arms == s, k] for s in (ARMS[0], arm)]
                results.append(
                    dict(
                        method=method,
                        arm=arm,
                        metric=target,
                        control=a.mean(),
                        treatment=b.mean(),
                        **contrast(a, b),
                    )
                )
    frame = pd.DataFrame(results)
    frame["holm_p"] = frame.groupby("method").p.transform(lambda p: holm(p.to_numpy()))
    base = frame[frame.method == "raw"].set_index(["arm", "metric"]).se
    frame["variance_reduction"] = [
        1 - (r.se / base.loc[r.arm, r.metric]) ** 2 for r in frame.itertuples()
    ]
    ratios = []
    for arm in ARMS[1:]:
        a, b = [ratio_values(y[arms == s, 2], y[arms == s, 0]) for s in (ARMS[0], arm)]
        ratios.append(dict(arm=arm, control=a.mean(), treatment=b.mean(), **contrast(a, b)))
    return frame, ratios


def null_replay(y, reps=2000):
    """Hypergeometric draws reproduce random shuffling of the fixed binary outcomes."""
    rng = np.random.default_rng(SEED)
    batch = len(y) // 8
    slots = [batch] * 8 + [len(y) - 8 * batch]
    draws = rng.multivariate_hypergeometric(slots, int(y.sum()), size=reps, method="marginals")
    totals = draws[:, :8].reshape(reps, 4, 2).cumsum(axis=1)
    n = batch * np.arange(1, 5)
    pooled = totals.sum(2) / (2 * n)
    se = np.sqrt(2 * pooled * (1 - pooled) / n)
    p = 2 * norm.sf(np.abs(totals[:, :, 0] - totals[:, :, 1]) / (n * se))
    return [
        dict(
            rule=name,
            reps=reps,
            reject=int(mask.sum()),
            rate=mask.mean(),
            mc_se=np.sqrt(mask.mean() * (1 - mask.mean()) / reps),
        )
        for name, mask in [
            ("fixed", p[:, -1] < 0.05),
            ("naive_4", p.min(1) < 0.05),
            ("bonferroni_4", p.min(1) < 0.05 / 4),
        ]
    ]


def study(d, out=OUT, baseline=0.10, delta=0.01):
    if set(d.segment) != set(ARMS) or d.isna().any().any() or not d.visit.isin([0, 1]).all():
        raise ValueError(
            "Use the three Hillstrom arms, complete pre-treatment fields and binary visits"
        )
    counts = [int((d.segment == a).sum()) for a in ARMS]
    stat, p = chisquare(counts)
    with threadpool_limits(limits=2):
        results, ratios = readout(d)
    results["method"] = results.method.astype(str)
    sim = null_replay(d.visit.to_numpy())
    save(out / "results.csv", results)
    save(out / "ratio.csv", ratios)
    save(out / "monitoring.csv", sim)
    save(
        out / "design.json",
        dict(
            n=len(d),
            allocation=dict(zip(ARMS, counts)),
            srm_chi2=stat,
            srm_p=p,
            planning_baseline=baseline,
            absolute_lift=delta,
            alpha=0.05,
            power=0.8,
            per_arm=plan(baseline, delta),
        ),
    )
    segments = []
    for name, g in d.groupby("newbie"):
        for arm in ARMS[1:]:
            a, b = [g.loc[g.segment == s, "visit"].to_numpy() for s in (ARMS[0], arm)]
            segments.append(dict(newbie=name, arm=arm, n=len(a) + len(b), **contrast(a, b)))
    save(out / "newbie.csv", segments)
    plot(results, sim, out)
    rows = results[(results.method == "cuped") & (results.metric == "visit")]
    report = ["# 随机实验读数", "", f"共 {len(d):,} 人。等额分配 SRM 检验 p = {p:.4f}。", ""]
    if p < 0.01:
        report.append("分组比例预警。先检查分流与日志完整性。")
    for r in rows.itertuples():
        report.append(
            f"- {r.arm} 相对不触达组，访问率相差 {r.effect * 100:+.2f} 个百分点，逐项 95% 区间为 [{r.low * 100:.2f}, {r.high * 100:.2f}]，Holm 校正 p = {r.holm_p:.3g}。"
        )
    report += ["", "两种触达策略分别与对照比较。净收益判断还需触达成本与毛利。"]
    (out / "readout.md").write_text("\n".join(report) + "\n", encoding="utf8")
    print("\n".join(report))


def plot(frame, sim, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.3, 3.45), layout="constrained")
    for i, r in enumerate(frame[frame.metric == "visit"].itertuples()):
        color = TEAL if r.arm == ARMS[1] else RUST
        ax.plot([100 * r.low, 100 * r.high], [i, i], color=color, lw=2)
        ax.scatter(100 * r.effect, i, color=color)
    ax.set(
        yticks=np.arange(6),
        yticklabels=[
            "Mens / raw",
            "Womens / raw",
            "Mens / history",
            "Womens / history",
            "Mens / CUPED",
            "Womens / CUPED",
        ],
        xlabel="Visit rate difference (pp)",
    )
    ax.set_title("Campaign vs control  /  95% CI", loc="left", pad=12)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15)
    pct = [100 * r["rate"] for r in sim]
    bars = bx.bar(
        ["Fixed", "4 looks", "4 looks + correction"], pct, color=[GREY, RUST, TEAL], width=0.55
    )
    bx.bar_label(bars, fmt="%.2f%%", padding=11)
    bx.axhline(5, color="#263950", linestyle="--", lw=1, zorder=0)
    bx.set(ylabel="Rejection rate (%)", ylim=(0, max(pct) * 1.25))
    bx.set_title("A/A replay  /  2,000 shuffles", loc="left", pad=12)
    finish(fig, out / "comparison.svg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, help="Local CSV in the same three-arm schema")
    parser.add_argument("--baseline", type=float, default=0.10)
    parser.add_argument("--delta", type=float, default=0.01)
    args = parser.parse_args()
    print("Planned users per arm:", plan(args.baseline, args.delta))
    study(
        pd.read_csv(args.file or source("hillstrom.csv")),
        DATA / "custom_trial" if (args.file or args.baseline != 0.1 or args.delta != 0.01) else OUT,
        args.baseline,
        args.delta,
    )


if __name__ == "__main__":
    main()
