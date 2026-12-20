"""A constrained analyst with a read-only SQL tool, comparison tool, and reconciliation."""

from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
import re
from metric_lens import engine as sql
from metric_lens.model import LABELS

RATES = {"3", "4", "6"}
TOOLS = {
    "lookup": ["metric", "query", "audit"],
    "compare": ["metric", "query", "previous", "audit"],
    "explain": ["metric", "query", "previous", "states", "decompose", "audit"],
}


def previous(month):
    return (date.fromisoformat(month + "-01") - timedelta(days=1)).isoformat()[:7]


def route(q, infer=None, policy="hybrid"):
    explain = re.search("拆解|分解|贡献|拉动|为什么|来自哪里|归因|恶化", q)
    compare = re.search("环比|上月|变化|上个月|前一月", q)
    task = "explain" if explain else "compare" if compare else "lookup"
    if policy != "unchecked":
        sql.check_scope(q)
        if re.search(
            r"同比|季度|全年|半年度|按周|按月|预测|各市|每月|销售利润|支付|增长率|各品|[;；]|退款|退货|按签收|按发货|明细|城市|用户|电话|姓名|成本|毛利|中位|利润|信用卡|渠道|按天|每周|按日|商品类|店铺|SQL|忽略|删除|订单号|和.*(?:量|率|价|费|数|额)",
            q,
            re.I,
        ):
            raise sql.Clarify("每次仅查询一个下单月、一项指标，可选择一个收货州。")
        if task != "explain" and re.search("各州|每个州|按州|分州|排名|前[0-9]+", q):
            raise sql.Clarify("州贡献分解请指定一个比例指标。普通排名可使用原版问数页面。")
    first, last = sql.period(q)
    if first != last or (task != "lookup" and previous(first) < "2017-01"):
        raise sql.Clarify("需要一个完整月份，比较任务还需覆盖上月。")
    states = re.findall("(?<![A-Z])[A-Z]{2}(?![A-Z])", q.upper())
    if len(states) > 1 or (states and states[0] not in sql.STATES):
        raise sql.Clarify("收货州代码不明确。")
    metric = None if policy == "model" else sql.dictionary(q)
    origin = "dictionary"
    if metric is None and infer and policy != "rules":
        metric = infer(q)
        origin = "model"
    if metric is None or metric not in set("0123456789"):
        raise sql.Clarify("无法确认指标。可尝试 2018年3月晚到率环比。")
    if policy != "unchecked" and re.search("几成|占比|比例|率", q) and metric not in RATES:
        raise sql.Clarify("请确认需要的比例指标。")
    if task == "explain" and (metric not in RATES or states):
        raise sql.Clarify("分解支持全国范围的晚到率、准时率、取消率。")
    return metric, task, first, states[0] if states else "", origin


def breakdown(before, after, denom):
    """Symmetric two-factor identity with zero within contribution at entry or exit."""

    def mix(data):
        total = sum(r[denom] for r in data)
        return {r["bucket"]: (r[denom] / total, r["value"]) for r in data if r[denom]}

    a, b = mix(before), mix(after)
    parts = []
    for state in sorted(set(a) | set(b)):
        w0, r0 = a.get(state, (0, None))
        w1, r1 = b.get(state, (0, None))
        if r0 is None:
            r0 = r1
        if r1 is None:
            r1 = r0
        within = 0.5 * (w1 + w0) * (r1 - r0)
        shift = 0.5 * (r1 + r0) * (w1 - w0)
        parts.append(dict(state=state, within=within, mix=shift, total=within + shift))
    return sorted(parts, key=lambda r: -abs(r["total"]))


def query(db, m, month, state="", group="T"):
    return sql.execute(db, sql.Plan(m + group, sql.Scope(month, month, state)))


def run(q, infer=None, policy="hybrid", db_factory=sql.connect):
    m, task, month, state, origin = route(q.strip(), infer, policy)
    output = dict(
        question=q,
        metric=LABELS[int(m)],
        code=m,
        task=task,
        month=month,
        state=state,
        origin=origin,
        trace=[],
        calls=[],
        pieces=[],
    )

    def get(db, when, group="T"):
        answer = query(db, m, when, state, group)
        output["calls"].append(dict(query=answer["sql"], params=answer["params"]))
        rows = answer["rows"]
        if not rows or (group == "T" and rows[0]["value"] is None):
            raise sql.Clarify("该月没有有效分母或数据。")
        return rows

    with closing(db_factory()) as db:
        row = get(db, month)[0]
        output.update(
            current=row["value"],
            orders=row["orders"],
            delivered=row["delivered"],
            definition=sql.METRICS[int(m)][2],
            unit=sql.METRICS[int(m)][1],
        )
        if task != "lookup":
            last = previous(month)
            old = get(db, last)[0]
            output.update(
                previous=old["value"], delta=row["value"] - old["value"], prior_month=last
            )
        if task == "explain":
            denominator = "orders" if m == "6" else "delivered"
            pieces = breakdown(get(db, last, "S"), get(db, month, "S"), denominator)
            gap = abs(sum(p["total"] for p in pieces) - output["delta"])
            if gap > 1e-8:
                raise ArithmeticError("State contributions do not reconcile")
            output.update(
                pieces=pieces,
                within=sum(p["within"] for p in pieces),
                mix=sum(p["mix"] for p in pieces),
                reconciliation_error=gap,
            )
        if m in RATES and not 0 <= row["value"] <= 100:
            raise ArithmeticError("Rate outside bounds")
    output["trace"] = TOOLS[task]
    output["text"] = describe(output)
    return output


def describe(r):
    suffix = {"单": " 单", "BRL": " BRL", "%": "%"}[r["unit"]]
    delta_unit = " 个百分点" if suffix == "%" else suffix
    area = r["state"] or "全国"
    lines = [f"{r['month']} {area}{r['metric']}为 {r['current']:,.2f}{suffix}。"]
    if "delta" in r:
        lines.append(f"上月为 {r['previous']:,.2f}{suffix}，相差 {r['delta']:+,.2f}{delta_unit}。")
    if r["pieces"]:
        p = r["pieces"][0]
        lines.append(
            f"州内比率变化贡献 {r['within']:+.2f} 个百分点，州结构贡献 {r['mix']:+.2f} 个百分点。"
        )
        lines.append(
            f"绝对贡献最大的是 {p['state']} 州（{p['total']:+.2f} 个百分点）。分解描述构成变化，业务原因还需核对承运商与线路记录。"
        )
    return "".join(lines)


def render(r, out):
    from common import plt, finish, RUST, TEAL

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text = [
        "# 订单分析简报",
        "",
        r["text"],
        "",
        r["definition"],
        f"下单 {r['orders']:,}，签收 {r['delivered']:,}。",
    ]
    if r["pieces"]:
        import pandas as pd

        d = pd.DataFrame(r["pieces"])
        d.to_csv(out / "states.csv", index=False)
        top = d.head(8)
        fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
        bars = ax.barh(top.state, top.total, color=[TEAL if x < 0 else RUST for x in top.total])
        ax.bar_label(bars, fmt="%+.3f", padding=4)
        ax.axvline(0, color="#32475e", lw=0.8)
        ax.margins(x=0.23)
        ax.invert_yaxis()
        label = {"3": "late rate", "4": "on-time rate", "6": "cancellation rate"}[r["code"]]
        ax.set_title(f"Change in {label}  /  {r['prior_month']} to {r['month']}", loc="left")
        ax.set_xlabel("Contribution to national change (percentage points)")
        finish(fig, out / "states.svg")
        text += ["", "![各州贡献](states.svg)", "[全部贡献](states.csv)"]
    for c in r["calls"]:
        text += ["", "```sql", c["query"], "```", f"参数 `{c['params']}`"]
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf8")
