"""Score retrieval, program execution, numeric answers, latency and recovery separately."""

import argparse
import math
from pathlib import Path

import pandas as pd

from lab_utils import DATA, interval, save
from report_rag.reader import cells, formula, resolve, rule, select_row

from .infer import OUT, tasks
from .specialist import OPS, predict_ops, proposed

METHODS = ("bm25_rule", "rank_rule", "direct", "calculator", "checked", "specialist", "routed")


def match(answer, target):
    return answer is not None and math.isfinite(answer) and abs(answer - float(target)) <= 1e-5


def answer(page, q, key, method, raw=""):
    if not key:
        return None, "", "missing"
    fields = cells(page, key)
    plan = ""
    try:
        if method == "direct":
            return float(raw), "", "number"
        if method.endswith("rule"):
            plan = rule(q, fields)
        elif method == "checked":
            plan = resolve(q, fields, raw)
        else:
            plan = raw
        return formula(fields, plan), plan, "ok"
    except (ValueError, ZeroDivisionError):
        return None, plan, "invalid"


def diagnostics(frame, cases, log, specialist, out):
    """Replay the same rows and cached plans while changing one component at a time."""
    scores = frame.pivot(index="id", columns="method", values="grounded")
    reference = scores.checked
    intermediate = {}
    for page, _ in cases:
        qid, qa = page["id"], page["qa"]
        rec = log.loc[(qid, "plan")]
        hit = rec.key in qa["gold_inds"]
        ok = False
        if hit:
            fields = cells(page, rec.key)
            cmd = resolve(qa["question"], fields, rec.output, check_years=False)
            value, _, _ = answer(page, qa["question"], rec.key, "calculator", cmd)
            ok = match(value, qa["exe_ans"])
        intermediate[qid] = int(ok)
    stages = {
        "calculator": scores.calculator,
        "validity_only": pd.Series(intermediate).reindex(reference.index),
        "validity_and_years": reference,
    }
    baseline = scores.calculator
    stages_out = []
    for name, result in stages.items():
        stages_out.append(
            dict(
                stage=name,
                grounded=result.sum(),
                won=(result > baseline).sum(),
                lost=(result < baseline).sum(),
            )
        )
        baseline = result
    save(out / "repairs.csv", stages_out)
    confidence = pd.Series({k: v[1] for k, v in specialist.items()}).reindex(reference.index)
    time_ms = log.xs("plan", level="policy").ms.astype(int).reindex(reference.index)
    pages = frame.drop_duplicates("id").set_index("id").page.reindex(reference.index)
    budget = []
    for threshold in [0.0, 0.5, 0.65, 0.75, 0.85, 0.95, 1.0]:
        use_model = (confidence < threshold) & log.xs("plan", level="policy").key.reindex(
            reference.index
        ).ne("")
        result = scores.specialist.where(~use_model, reference)
        budget.append(
            dict(
                threshold=threshold,
                calls=use_model.sum(),
                grounded=result.sum(),
                plan_seconds=time_ms[use_model].sum() / 1000,
                **interval(result - reference, pages),
            )
        )
    save(out / "budget.csv", budget)


def run(calls, out=OUT):
    log = pd.read_csv(calls, dtype=str, keep_default_na=False).set_index(
        ["id", "policy"], verify_integrity=True
    )
    cases = list(tasks())
    if len(log) != 2 * len(cases):
        raise ValueError("Expected one plan and one direct answer per task")
    rows = []
    specialist = predict_ops(cases)
    for p, rank in cases:
        qid = p["id"]
        qa = p["qa"]
        expected = OPS[qa["program"].partition("(")[0]]
        for method in METHODS:
            key = select_row(rank["bm25" if method == "bm25_rule" else "full"])
            rec = log.loc[(qid, "direct" if method == "direct" else "plan")]
            if not method.endswith("rule") and (key or "") != rec.key:
                raise ValueError(
                    "Saved call and retrieved evidence differ. Rebuild calls before scoring."
                )
            op, confidence = specialist[qid]
            use_small = method == "specialist" or (method == "routed" and confidence >= 0.75)
            if key and use_small:
                action = proposed(qa["question"], cells(p, key), op)
                value, plan, status = answer(p, qa["question"], key, "calculator", action)
            else:
                impl = "checked" if method == "routed" else method
                value, plan, status = answer(p, qa["question"], key, impl, rec.output)
            hit = key in qa["gold_inds"]
            numeric = match(value, qa["exe_ans"])
            ok = numeric and hit
            op_ok = bool(plan and plan.split()[0] == expected)
            reason = (
                "correct"
                if ok
                else "retrieval"
                if not hit
                else "invalid"
                if value is None
                else ("operation" if method != "direct" and not op_ok else "value")
            )
            rows.append(
                dict(
                    id=qid,
                    page=p["filename"],
                    method=method,
                    operation=expected,
                    hit=int(hit),
                    valid=int(value is not None),
                    op_match=int(op_ok) if method != "direct" else None,
                    numeric=int(numeric),
                    grounded=int(ok),
                    error=reason,
                    llm=int(
                        bool(key)
                        and method in ("calculator", "checked", "direct", "routed")
                        and not use_small
                    ),
                    changed=int(method == "checked" and plan != rec.output),
                    call=plan,
                )
            )
    frame = pd.DataFrame(rows)
    save(out / "decisions.csv", frame)
    diagnostics(frame, cases, log, specialist, out)
    stats = frame.groupby("method", sort=False)
    tab = stats[["hit", "valid", "numeric", "grounded", "changed", "llm"]].sum()
    tab["n"] = stats.size()
    tab["rate"] = stats.grounded.mean()
    tab["operator_rate"] = stats.op_match.mean()
    save(out / "metrics.csv", tab.reset_index())
    save(
        out / "by_tool.csv",
        frame.groupby(["method", "operation"]).grounded.agg(["size", "sum", "mean"]).reset_index(),
    )
    save(out / "errors.csv", frame.groupby(["method", "error"]).size().rename("n").reset_index())
    paired = frame.pivot(index=["id", "page"], columns="method", values="grounded")
    contrasts = []
    for a, b in [
        ("rank_rule", "bm25_rule"),
        ("calculator", "direct"),
        ("checked", "calculator"),
        ("checked", "direct"),
        ("checked", "rank_rule"),
        ("specialist", "checked"),
        ("routed", "checked"),
        ("routed", "specialist"),
    ]:
        diff = paired[a] - paired[b]
        contrasts.append(
            dict(
                a=a,
                b=b,
                won=int((diff > 0).sum()),
                lost=int((diff < 0).sum()),
                **interval(diff, paired.index.get_level_values(1)),
            )
        )
    save(out / "contrasts.csv", contrasts)
    timings = log.ms.astype(int).groupby(level="policy").quantile([0.5, 0.95]).unstack()
    timings.columns = ["median_ms", "p95_ms"]
    save(out / "latency.csv", timings.reset_index())
    print(tab.to_string())
    print("Pages", frame.page.nunique())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=Path, help="Score another model in calls.csv format")
    args = parser.parse_args()
    run(args.calls or OUT / "calls.csv", DATA / "other_model" if args.calls else OUT)
