"""Build an order-grain mart locally and export only the state-month rollup."""

import argparse
import json
import sqlite3
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT = ROOT / "results"
URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
FIELDS = {
    "orders": "order_id customer_id order_status order_purchase_timestamp order_approved_at order_delivered_customer_date order_estimated_delivery_date",
    "customers": "customer_id customer_state",
    "items": "order_id order_item_id seller_id product_id price freight_value",
    "sellers": "seller_id seller_state",
    "products": "product_id product_weight_g product_height_cm product_length_cm product_width_cm",
}


def build(archive):
    with zipfile.ZipFile(archive) as z, sqlite3.connect(":memory:") as db:
        tables = {}
        for table, fields in FIELDS.items():
            stem = "order_items" if table == "items" else table
            with z.open(f"olist_{stem}_dataset.csv") as file:
                df = pd.read_csv(file, usecols=fields.split())
            tables[table] = df
            df.to_sql(table, db, index=False)
        orders = pd.read_sql_query(
            (ROOT / "mart.sql").read_text(encoding="utf8"),
            db,
            parse_dates=["purchased", "approved", "received", "due"],
        )
    lines = tables["items"]
    if len(orders) != len(tables["orders"]) or not orders.order_id.is_unique:
        raise ValueError("Order grain changed after joining")
    if lines.duplicated(["order_id", "order_item_id"]).any() or orders["items"].sum() != len(lines):
        raise ValueError("Line items do not reconcile")
    for col, raw in [("goods", "price"), ("freight", "freight_value")]:
        if orders[col].sum() != (lines[raw] * 100).round().sum():
            raise ValueError(f"Unbalanced {col}")
    return orders


def aggregate(orders):
    d = orders.loc[orders.purchased.between("2017-01-01", "2018-08-01", inclusive="left")].copy()
    delivered = d.status.eq("delivered") & d.received.notna()
    d["month"] = d.purchased.dt.strftime("%Y-%m")
    d["orders"] = 1
    d["delivered"] = delivered.astype(int)
    d["late"] = (delivered & (d.received.dt.normalize() > d.due)).astype(int)
    d["canceled"] = d.status.eq("canceled").astype(int)
    for k in ("goods", "freight"):
        d[k] = d[k].where(delivered, 0).fillna(0).astype(int)
    fields = ["orders", "delivered", "late", "canceled", "goods", "freight"]
    return d.groupby(["month", "state"], as_index=False)[fields].sum()


def prepare(archive):
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        urlretrieve(URL, tmp)
        if not zipfile.is_zipfile(tmp):
            raise ValueError("Please download the Olist archive manually. See README.")
        tmp.replace(archive)
    orders = build(archive)
    orders.to_pickle(CACHE / "orders.pkl")
    cube = aggregate(orders)
    cube.to_csv(OUT / "monthly.csv", index=False)
    audit = {
        "raw_orders": len(orders),
        "items": int(orders["items"].sum()),
        "missing_items": int(orders["items"].isna().sum()),
        "delivered_missing_time": int(
            (orders.status.eq("delivered") & orders.received.isna()).sum()
        ),
        "canceled_with_time": int((orders.status.eq("canceled") & orders.received.notna()).sum()),
        "months": int(cube.month.nunique()),
        "cells": len(cube),
        "cube_totals": cube.sum(numeric_only=True).to_dict(),
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=CACHE / "olist.zip")
    prepare(parser.parse_args().archive)
