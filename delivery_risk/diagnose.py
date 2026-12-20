"""Monthly rate reconciliation and denominator sensitivity, using the order-level mart."""

import pandas as pd

from field_agent.agent import run
from lab_utils import ROOT, save
from metric_lens.engine import CUBE

OUT = ROOT / "delivery_risk/results"


def audit():
    d = pd.read_pickle(OUT.parent / "cache/orders.pkl")
    d = d[d.purchased.between("2017-01-01", "2018-08-01", inclusive="left")].copy()
    signed = d.status.eq("delivered") & d.received.notna()
    d["signed"] = signed
    d["late"] = signed & (d.received.dt.normalize() > d.due)
    d["after_midnight"] = signed & (d.received > d.due)
    d["month"] = d.purchased.dt.strftime("%Y-%m")
    report = d.groupby("month").agg(
        orders=("month", "size"),
        delivered=("signed", "sum"),
        late=("late", "sum"),
        timestamp_late=("after_midnight", "sum"),
    )
    cube = pd.read_csv(CUBE).groupby("month")[["orders", "delivered", "late"]].sum()
    pd.testing.assert_frame_equal(report[cube.columns], cube, check_dtype=False)
    report["calendar_pct"] = 100 * report.late / report.delivered
    report["all_orders_pct"] = 100 * report.late / report.orders
    report["timestamp_pct"] = 100 * report.timestamp_late / report.delivered
    report["same_day"] = report.timestamp_late - report.late
    save(OUT / "denominators.csv", report.reset_index())
    changes = []
    for m in report.index[1:]:
        r = run(f"{m}晚到率按州拆解")
        diff = report.calendar_pct.diff().loc[m]
        if abs(r["delta"] - diff) > 1e-8:
            raise ArithmeticError(m)
        changes.append(
            dict(
                month=m,
                change_pp=diff,
                within=r["within"],
                mix=r["mix"],
                largest=r["pieces"][0]["state"],
                contribution=r["pieces"][0]["total"],
                reconciliation=r["reconciliation_error"],
            )
        )
    save(OUT / "changes.csv", changes)
    print(report.loc[["2018-02", "2018-03"]].to_string())


if __name__ == "__main__":
    audit()
