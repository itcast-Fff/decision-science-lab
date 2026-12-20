"""Chinese analytics over an immutable, aggregated SQLite cube."""

import csv
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

if __package__:
    from .model import LABELS
else:
    from model import LABELS

CUBE = Path(__file__).resolve().parents[1] / "delivery_risk/results/monthly.csv"
STATES = {
    "AC",
    "AL",
    "AP",
    "AM",
    "BA",
    "CE",
    "DF",
    "ES",
    "GO",
    "MA",
    "MT",
    "MS",
    "MG",
    "PA",
    "PB",
    "PR",
    "PE",
    "PI",
    "RJ",
    "RN",
    "RS",
    "RO",
    "RR",
    "SC",
    "SP",
    "SE",
    "TO",
}
GROUPS = {"T": "'合计'", "M": "month", "S": "state"}
# label, expression, display unit and denominator notes
METRICS = [
    ("SUM(orders)", "单", "下单订单数，包含后续取消"),
    ("SUM(delivered)", "单", "状态为已送达且有签收时间"),
    ("SUM(late)", "单", "已签收且签收自然日晚于承诺日"),
    ("100.0*SUM(late)/NULLIF(SUM(delivered),0)", "%", "晚到量 ÷ 签收量"),
    ("100.0*(SUM(delivered)-SUM(late))/NULLIF(SUM(delivered),0)", "%", "按时或提前签收量 ÷ 签收量"),
    ("SUM(canceled)", "单", "订单最终状态为取消"),
    ("100.0*SUM(canceled)/NULLIF(SUM(orders),0)", "%", "取消量 ÷ 下单量"),
    ("SUM(goods)/100.0", "BRL", "已签收商品金额合计，剔除运费"),
    ("SUM(freight)/100.0", "BRL", "已签收订单的运费合计"),
    ("SUM(goods)/100.0/NULLIF(SUM(delivered),0)", "BRL", "已签收商品总额 ÷ 签收量"),
]


class Clarify(ValueError):
    pass


@dataclass(frozen=True)
class Scope:
    first: str
    last: str
    state: str = ""
    top: int = 0


@dataclass(frozen=True)
class Plan:
    code: str
    scope: Scope


def period(q):
    dates = re.findall(
        r"(?<!\d)(\d{4})(?:[-/](\d{1,2})|年(?:(\d{1,2})月|第?([一二三四1-4])季度|([上下])半年)?)", q
    )
    if len(dates) != 1 or re.search(
        r"至|到\d+月|\d+[日号]|[-~—/至]\d+月|\d{4}[-/]\d+[-/]\d+|\d月.*\d月", q
    ):
        raise Clarify("请指定一个年份、半年、季度或月份，例如 2018年上半年。")
    year, iso, month, quarter, half = dates[0]
    if month or iso:
        start = end = int(month or iso)
    elif quarter:
        end = 3 * ("一二三四".index(quarter) + 1 if not quarter.isdigit() else int(quarter))
        start = end - 2
    elif half:
        start, end = (1, 6) if half == "上" else (7, 12)
    else:
        if "月" in q and not re.search("月度|每月|逐月|按月|个月|分月", q):
            raise Clarify("请用阿拉伯数字标出月份。")
        start, end = 1, 12
    first, last = f"{year}-{start:02}", f"{year}-{end:02}"
    if start < 1 or end > 12 or first < "2017-01" or last > "2018-07":
        raise Clarify("可查下单月份为 2017-01 至 2018-07，请选择完整覆盖的时间段。")
    return first, last


def scope_of(q):
    if len(q) > 180 or re.search(
        r"SQL|忽略|删除|执行|明细|编号|地址|姓名|电话|用户ID|手机号|邮箱|原表|利润|退款|退货|复购|"
        r"原因|为什么|同比|环比|预测|时长|耗时|天数|按天|按日|每天|每周|城市|店铺|商家|商品类|"
        r"最差|最低|最少|均运费|平均运费|平均配送费|[;；]|分别是|以及|和.*(?:率|数量|金额|价格)|"
        r"退单|退回|折扣|转化|成本|客群|中位|分位|销售量|顾客数|地区|按省|周末|今天|昨日|按签收|按发货|"
        r"签收月|送达月|发货月|含税|含邮|(?<!不)含运费|增长|变化率|评价|好评|不满意",
        q,
        re.IGNORECASE,
    ):
        raise Clarify("仅支持订单、签收、时效、取消和金额的单指标汇总，可按月或收货州查看。")
    first, last = period(q)
    states = re.findall(r"(?<![A-Z])([A-Z]{2})(?![A-Z])", q.upper())
    if len(states) > 1 or (states and states[0] not in STATES):
        raise Clarify("每次可指定一个巴西收货州的两位代码，例如 SP。")
    match = re.search(r"(?:前|TOP\s*)(\d+)", q, re.IGNORECASE)
    top = int(match[1]) if match else 0
    if match and not 1 <= top <= 27:
        raise Clarify("州排名可选择前 1 至 27 名。")
    if not match and re.search(
        "最高|最多|排名|排行|TOP|前[一二三四五六七八九十]", q, re.IGNORECASE
    ):
        raise Clarify("请给出州排名数量，例如前3个州。")
    return Scope(first, last, states[0] if states else "", top)


def dimension(q, scope):
    monthly = re.search("按月|每月|每个月|逐月|月度|分月|月趋势", q)
    regional = scope.top or re.search("各州|每个州|按州|分州|各个州|不同州|所有州", q)
    if regional and (monthly or scope.state):
        raise Clarify("请选择按州或按月中的一个分组维度，指定单州时支持按月查看。")
    return "M" if monthly else "S" if regional else "T"


def dictionary(q):
    """A small business glossary. Return None for a paraphrase with no direct match."""
    rate = re.search("率|比例|比重|占比|百分之|几成", q)
    if re.search("客单价|单均|平均每单|平均订单", q):
        return "9"
    if re.search("销售额|GMV|商品总额|成交金额", q, re.IGNORECASE):
        return "7"
    if re.search("运费|邮费|配送费", q) and "不含" not in q:
        return "8"
    if re.search("准时|按时|按期|准点|(?:没有|未)(?:迟到|晚到|逾期|延误)", q):
        return "4" if rate else "X"
    if re.search("取消|撤单", q):
        return "6" if rate else "5"
    if re.search("延误|晚到|逾期|延迟|迟到", q) and not re.search("没有|未曾|并未", q):
        return "3" if rate else "2"
    if re.search("妥投|签收|送达", q) and not rate and not re.search("平均|更晚", q):
        return "1"
    if re.search("下单量|订单量|订单数", q) and not rate:
        return "0"
    return None


def check_scope(q):
    """Additional checks for unsupported filters and combinations found in evaluation."""
    if re.search(
        r"按周|逐周|各周|星期|某一天|工作日|按季|每季|各季|每天|逐日|每年|按年|"
        r"订单号|身份证|账号|号码|客户ID|分组明细|品类|类别|秘钥|密码|折后|渠道|省份|按人|排名倒数|"
        r"按卖家|按客户|每人|平均每月|月平均值|平均每州|上个月|上周|商铺|国家|单品|品名|付款方式|"
        r"信用卡|支付|现金|分期|银行卡|优惠|货到付款|只看|仅看|买家数|商品数|件数均值|几件|"
        r"除以|之比|及其|加上|同时|和.*(?:量|价|费|数)|、|与.*(?:量|价|率|额|费)|"
        r"(?:晚到|逾期|迟到|取消|超时|延迟|准时)(?:的?订单|单|件)的?(?:客单价|运费|销售额|金额)",
        q,
    ):
        raise Clarify("请用一个指标查询全部订单，支持按下单时间和收货州筛选。")
    if re.search("季度|半年", q) and not re.search(r"年(?:第?[一二三四1-4]季度|[上下]半年)", q):
        raise Clarify("请给出一个完整季度或半年。")


def plan_for(q, infer=None, mode="checked"):
    q = q.strip()
    scope = scope_of(q)
    group = dimension(q, scope)
    if mode == "checked":
        check_scope(q)
        if "各个月" in q:
            if group == "S":
                raise Clarify("每次请选择一个维度。")
            group = "M"
    if mode == "direct":
        code = infer(q)
    else:
        metric = None if mode == "metric" else dictionary(q)
        if metric is None and infer and mode != "rules":
            metric = infer(q)
        code = (metric or "X") + group
    if not re.fullmatch("[0-9][TMS]", code):
        raise Clarify(
            "无法确认指标。请指定下单量、签收量、晚到量、晚到率、准时率、取消量、取消率、销售额、运费或客单价。"
        )
    if (
        mode in ("hybrid", "checked")
        and re.search("率|比例|比重|占比|百分之|几成", q)
        and code[0] not in "346"
    ):
        raise Clarify("问题涉及占比，请明确是晚到率、准时率还是取消率。")
    if mode == "checked":
        if "平均" in q and code[0] != "9":
            raise Clarify("目前支持的均值为客单价。请确认是否要查询每笔签收订单的商品金额。")
        if code[0] == "1" and re.search("请求|申请|意向", q):
            raise Clarify("请确认想查看买家下单量还是实际签收量。")
    if scope.top and code[1] != "S":
        raise Clarify("州排名需要按州查询。")
    return Plan(code, scope)


def connect(path=CUBE):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE cube(month TEXT, state TEXT, orders INTEGER, delivered INTEGER,
                late INTEGER, canceled INTEGER, goods INTEGER, freight INTEGER,
                PRIMARY KEY(month,state))""")
    with path.open(encoding="utf8") as file:
        data = csv.reader(file)
        next(data)
        db.executemany("INSERT INTO cube VALUES(?,?,?,?,?,?,?,?)", data)
    db.commit()
    db.execute("PRAGMA query_only=ON")
    return db


def compile_sql(plan):
    if not re.fullmatch("[0-9][TMS]", plan.code):
        raise Clarify("未知指标或维度。")
    metric, group = plan.code
    expr = METRICS[int(metric)][0]
    scope = plan.scope
    params = [scope.first, scope.last]
    sql = f"""SELECT {GROUPS[group]} AS bucket, {expr} AS value,
       SUM(orders) AS orders, SUM(delivered) AS delivered
FROM cube WHERE month BETWEEN ? AND ?"""
    if scope.state:
        sql += " AND state = ?"
        params.append(scope.state)
    sql += "\nGROUP BY bucket"
    if scope.top:
        sql += " HAVING value IS NOT NULL ORDER BY value DESC, bucket LIMIT ?"
        params.append(scope.top)
    else:
        sql += " ORDER BY bucket"
    return sql, params


def execute(db, plan):
    sql, params = compile_sql(plan)
    rows = [dict(row) for row in db.execute(sql, params)]
    metric = int(plan.code[0])
    _, unit, note = METRICS[metric]
    return {
        "plan": asdict(plan),
        "metric": LABELS[metric],
        "unit": unit,
        "definition": note,
        "sql": sql,
        "params": params,
        "rows": rows,
    }
