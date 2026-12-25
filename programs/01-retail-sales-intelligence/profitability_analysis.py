"""Profitability calculations for QORVEX-SarayeTel.

Run from repository root:
    python programs/01-retail-sales-intelligence/profitability_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


def calculate_profitability(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy enriched with line-level gross profit and margin.

    Input is one row per order item. All monetary values are in major units.
    """
    result = df.copy()
    required = {"estimated_sales", "purchase_cost", "gross_sales", "discount_amount"}
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(f"Missing required loader columns: {sorted(missing)}")

    result["gross_profit"] = result["estimated_sales"] - result["purchase_cost"]
    result["gross_margin_pct"] = (
        result["gross_profit"].div(result["estimated_sales"].where(result["estimated_sales"] != 0))
        * 100
    )
    result["gross_margin_pct"] = result["gross_margin_pct"].fillna(0.0)
    return result


def summarize_profitability(df: pd.DataFrame) -> dict[str, float | int]:
    if df.empty:
        return {
            "order_count": 0, "customer_count": 0, "units_sold": 0.0,
            "gross_sales": 0.0, "discounts": 0.0, "net_sales": 0.0,
            "cost_of_goods_sold": 0.0, "gross_profit": 0.0, "gross_margin_pct": 0.0,
        }

    net_sales = float(df["estimated_sales"].sum())
    cost = float(df["purchase_cost"].sum())
    profit = net_sales - cost
    return {
        "order_count": int(df["order_id"].nunique()),
        "customer_count": int(df["customer_id"].nunique()),
        "units_sold": float(df["quantity"].sum()),
        "gross_sales": float(df["gross_sales"].sum()),
        "discounts": float(df["discount_amount"].sum()),
        "net_sales": net_sales,
        "cost_of_goods_sold": cost,
        "gross_profit": profit,
        "gross_margin_pct": (profit / net_sales * 100) if net_sales else 0.0,
    }


def group_profitability(df: pd.DataFrame, dimensions: list[str]) -> pd.DataFrame:
    """Aggregate line-level measures at a selected dimension."""
    if df.empty:
        return pd.DataFrame()
    grouped = (
        df.groupby(dimensions, dropna=False)
        .agg(
            orders=("order_id", "nunique"),
            customers=("customer_id", "nunique"),
            units_sold=("quantity", "sum"),
            gross_sales=("gross_sales", "sum"),
            discounts=("discount_amount", "sum"),
            net_sales=("estimated_sales", "sum"),
            cost_of_goods_sold=("purchase_cost", "sum"),
        )
        .reset_index()
    )
    grouped["gross_profit"] = grouped["net_sales"] - grouped["cost_of_goods_sold"]
    grouped["gross_margin_pct"] = (
        grouped["gross_profit"] / grouped["net_sales"].where(grouped["net_sales"] != 0) * 100
    ).fillna(0.0)
    return grouped


def main() -> None:
    data = calculate_profitability(load_sales_data(order_statuses=["fulfilled"]))
    if data.empty:
        print("No fulfilled order lines found.")
        return
    currencies = sorted(data["currency_code"].dropna().unique())
    if len(currencies) != 1:
        raise ValueError("Multiple currencies found; aggregate only after FX conversion.")
    summary = summarize_profitability(data)
    currency = currencies[0]
    print(f"\nPROFITABILITY SUMMARY — {currency}")
    print("=" * 58)
    for key, value in summary.items():
        print(f"{key}: {value:,.2f}" if isinstance(value, float) else f"{key}: {value:,}")
    print("\nBY CATEGORY")
    print(group_profitability(data, ["category"]).sort_values("gross_profit", ascending=False).to_string(index=False))
    print("\nBY BRAND")
    print(group_profitability(data, ["brand"]).sort_values("gross_profit", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
