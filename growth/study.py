"""Three randomized marketing arms, capped policy learning and held-out evaluation."""
import numpy as np
import pandas as pd
from scipy.stats import chisquare
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from common import INK, RUST, TEAL, GREY, finish, output, plt, save_json, source

ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
FEATURES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]
RATES = (.10, .20, .30)
COST = .03


def learn(train, model):
    x = pd.get_dummies(train[FEATURES], columns=["zip_code", "channel"], dtype=float)
    x["history"] = np.log1p(x.history)
    fitted = []
    for arm in ARMS:
        mask = train.segment == arm
        clf = LogisticRegression(max_iter=500) if model == "logit" else (
            HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=7, min_samples_leaf=150,
                                           learning_rate=.06, l2_regularization=3, random_state=11))
        fitted.append(clf.fit(x[mask], train.loc[mask, "visit"]))

    def predict(frame):
        z = pd.get_dummies(frame[FEATURES], columns=["zip_code", "channel"], dtype=float)
        z["history"] = np.log1p(z.history)
        z = z.reindex(columns=x.columns, fill_value=0)
        return np.column_stack([clf.predict_proba(z)[:, 1] for clf in fitted])
    return predict


def assign(mu, q, rule, best):
    """Return per-customer action probabilities. A lottery meets the cap in expectation."""
    n = len(mu)
    policy = np.zeros_like(mu, dtype=float)
    policy[:, 0] = 1
    if rule == "lottery":
        policy[:, 0], policy[:, best] = 1-q, q
        return policy
    uplift = mu[:, 1:] - mu[:, [0]]
    scores = mu[:, 1:] if rule == "response" else uplift
    actions = scores.argmax(axis=1) + 1
    if rule == "single":
        actions[:] = best
    ranked = np.argsort(-scores[np.arange(n), actions-1], kind="stable")
    chosen = ranked[:int(q*n)]
    policy[chosen, 0] = 0
    policy[chosen, actions[chosen]] = 1
    return policy


def pseudo(frame, mu):
    """AIPW outcome by action under the original one-third assignment probability."""
    arm = pd.Categorical(frame.segment, categories=ARMS).codes
    row = np.arange(len(frame))
    dr = mu.copy()
    dr[row, arm] += 3 * (frame.visit.to_numpy() - mu[row, arm])
    return dr


def delta(scores, policy):
    return (scores * policy).sum(axis=1) - scores[:, 0]


def interval(z):
    center = float(np.mean(z))
    half = 1.96 * float(np.std(z, ddof=1)) / np.sqrt(len(z))
    return [round(float(1000*x), 4) for x in (center, center-half, center+half)]


def select(valid, predictions, best):
    rows = []
    dr = pseudo(valid, predictions["logit"])
    for name, risk in predictions.items():
        for q in RATES:
            policy = assign(risk, q, "personal", best)
            gain = delta(dr, policy).mean()
            rows.append(dict(model=name, coverage=q, visits_per_1000=gain*1000,
                             net_per_1000=1000*(gain-COST*q)))
    return pd.DataFrame(rows).sort_values("net_per_1000", ascending=False)


def chart(table, path):
    fig, ax = plt.subplots(figsize=(8.4, 3.55))
    labels = ["Random + one offer", "Response ranking", "Uplift + one offer", "Uplift + choice"]
    for i, row in table.iterrows():
        c = [GREY, INK, RUST, TEAL][i]
        ax.plot([row.low, row.high], [i,i], color=c, lw=2.5)
        ax.scatter(row.gain, i, s=75, color=c, zorder=3)
        ax.annotate(f"{row.gain:.1f}", (row.high, i), (8,0), textcoords="offset points", va="center", color=c)
    ax.set(yticks=range(4), yticklabels=labels, ylim=(-.55,3.6),
           xlim=(min(-2,table.low.min()-2), table.high.max()+6), xlabel="Estimated incremental visits per 1,000 eligible customers")
    ax.axvline(0, ls="--", lw=1, color=GREY)
    ax.set_title(f"Same contact budget ({table.coverage.iloc[0]:.0%})    /    Test estimates and 95% intervals", loc="left", pad=14)
    ax.grid(axis="x", alpha=.16)
    finish(fig, path)


def run():
    out = output("growth")
    raw = pd.read_csv(source("hillstrom.csv"))
    if len(raw) != 64000 or set(raw.segment) != set(ARMS):
        raise ValueError("Expected the original 64,000-customer, three-arm randomized trial.")
    raw = raw.sample(frac=1, random_state=2026).reset_index(drop=True)
    train, valid, test = raw.iloc[:32000], raw.iloc[32000:44800], raw.iloc[44800:]
    observed = raw.groupby("segment").agg(n=("visit","size"),visit_rate=("visit","mean"),
                                        conversion_rate=("conversion","mean"),mean_spend=("spend","mean"))
    observed.to_csv(out/"arm_audit.csv")
    best = ARMS.index(train[train.segment != ARMS[0]].groupby("segment").visit.mean().idxmax())
    models = {m:learn(train, m) for m in ["logit","tree"]}
    tuning = select(valid, {m:f(valid) for m,f in models.items()}, best)
    tuning.to_csv(out/"validation.csv", index=False)
    winner = tuning.iloc[0]
    q = float(winner.coverage)
    mu = models[winner.model](test)
    dr = pseudo(test, models["logit"](test))
    ipw = pseudo(test, np.zeros_like(mu))
    results, gains = [], {}
    for rule in ("lottery","response","single","personal"):
        policy = assign(mu, q, rule, best)
        gains[rule] = delta(dr, policy)
        g, lo, hi = interval(gains[rule])
        results.append(dict(rule=rule, coverage=q, gain=g, low=lo, high=hi,
                            ipw_gain=interval(delta(ipw,policy))[0],
                            mens_share=policy[:,1].mean(), womens_share=policy[:,2].mean(),
                            net_units_per_1000=g-q*COST*1000, break_even_cost=g/(1000*q)))
    table = pd.DataFrame(results)
    table.to_csv(out/"policy_test.csv", index=False)
    chart(table, out/"policy.svg")
    diffs = {r:interval(gains["personal"]-gains[r]) for r in ("lottery","response","single")}
    # Fix the recipients to isolate the effect of changing only the creative.
    same = assign(mu, q, 'personal', best)
    same[:,best] = 1-same[:,0]
    same[:,3-best] = 0
    diffs["fixed_recipients"] = interval(gains["personal"]-delta(dr, same))
    diffs["single_vs_lottery"] = interval(gains["single"]-gains["lottery"])
    save_json(dict(total=len(raw),train=len(train),validation=len(valid),test=len(test),
                   srm_p=float(chisquare(observed.n).pvalue),single_arm=ARMS[best],
                   chosen_model=winner.model,chosen_share=q,validation_net_positive=bool(winner.net_per_1000>0),
                   paired_differences_per_1000=diffs),out/"summary.json")
