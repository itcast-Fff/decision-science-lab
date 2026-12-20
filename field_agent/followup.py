"""Chinese follow-up questions over the original read-only order tools."""

import re

from .agent import previous, run, sql
from .router import replay

KEYS = [
    "订单量",
    "签收量",
    "晚到量",
    "晚到率",
    "准时率",
    "取消量",
    "取消率",
    "销售额",
    "运费",
    "客单价",
]


def month_after(ym):
    y, m = map(int, ym.split("-"))
    return f"{y + (m == 12):04d}-{m % 12 + 1:02d}"


class Orders:
    def __init__(self):
        self.last = None
        self.infer = replay()

    def ask(self, text):
        q = text.strip()
        if not self.last:
            result = run(q, self.infer)
        else:
            old = self.last
            if re.search(
                r"退款|退货|年度|同比|季度|利润|增长率|地址|用户|电话|删除|明细|每天|按天|每月|预测|[;；]|(?:和|与|及).*(?:量|数|率|价|额|费)",
                q,
            ):
                raise sql.Clarify("请用一个下单月和一项支持的指标。")
            year_month = re.findall(r"(\d{4})[-年](\d{1,2})月?", q)
            months = re.findall(r"(?<!\d)(\d{1,2})月", q)
            if len(months) > 1 or len(year_month) > 1 or re.search(r"\d{4}年(?!\d)", q):
                raise sql.Clarify("请只指定一个月份。")
            if year_month:
                y, m = year_month[0]
                period = f"{y}-{int(m):02d}"
            elif months:
                period = old["month"][:5] + f"{int(months[0]):02d}"
            elif re.search("下个?月|后一个月", q):
                period = month_after(old["month"])
            elif re.search("上个?月|前一个月", q) and not re.search("相比|对比|环比|比较|比上", q):
                period = previous(old["month"])
            else:
                period = old["month"]
            states = re.findall(r"(?<![A-Za-z])[A-Za-z]{2}(?![A-Za-z])", q.upper())
            if len(states) > 1 or (states and states[0] not in sql.STATES):
                raise sql.Clarify("请使用一个收货州代码。")
            state = states[0] if states else "" if "全国" in q else old["state"]
            if "贡献最大" in q or "这个州" in q:
                if not old["pieces"]:
                    raise sql.Clarify("请先在全国范围做一次按州分解。")
                state = old["pieces"][0]["state"]
            code = sql.dictionary(q)
            if (
                not year_month
                and not months
                and not states
                and code is None
                and not re.search(
                    r"全国|上个?月|下个?月|分解|拆解|为什么|环比|贡献最大|这个州|变化", q
                )
            ):
                raise sql.Clarify("请补充月份、指标、州代码或分析方式。")
            if code == "X":
                raise sql.Clarify("请明确需要的指标。")
            explain = re.search(r"按州|分解|拆解|为什么", q)
            compare = re.search(r"环比|变化|比较|相比|对比|比上", q)
            metric = KEYS[int(code or old["code"])]
            rewrite = (
                period + state + metric + ("按州分解" if explain else "环比" if compare else "")
            )
            result = run(rewrite, self.infer)
        self.last = result
        return result
