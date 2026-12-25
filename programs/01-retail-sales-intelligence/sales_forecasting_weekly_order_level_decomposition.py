from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = PROJECT_ROOT / "programs" / "01-retail-sales-intelligence"
OUTPUT_DIR = PROGRAM_DIR / "outputs" / "program_06_sales_forecasting"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
CHARTS_DIR = OUTPUT_DIR / "charts"

EXTREMES_FILE = EVALUATION_DIR / "weekly_revenue_driver_extremes.csv"
ORDERS_FILE = EVALUATION_DIR / "weekly_order_level_decomposition.csv"
PRODUCTS_FILE = EVALUATION_DIR / "weekly_product_mix_decomposition.csv"
WEEK_SUMMARY_FILE = EVALUATION_DIR / "weekly_extreme_period_summary.csv"
CHART_FILE = CHARTS_DIR / "weekly_extreme_period_revenue_composition.png"

# This script uses the project's shared loader and the existing SQLite database.
sys.path.insert(0, str(PROJECT_ROOT))
from shared.load_sales_data import load_sales_data


# --------------------------------------------------
# 2. LOAD FULFILLED ORDER ITEMS
# --------------------------------------------------

def load_order_items():
    df = load_sales_data(order_statuses=["fulfilled"])

    required = {
        "order_id",
        "order_number",
        "order_date",
        "order_item_id",
        "product_id",
        "sku",
        "model_name",
        "category",
        "brand",
        "quantity",
        "estimated_sales",
        "purchase_cost",
        "gross_profit",
        "branch_name",
        "staff_name",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Shared loader is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    if df["order_date"].isna().any():
        raise ValueError("Invalid order_date values found.")

    numeric_columns = [
        "quantity",
        "estimated_sales",
        "purchase_cost",
        "gross_profit",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[numeric_columns].isna().any().any():
        raise ValueError("Missing or non-numeric sales values found.")

    if df["order_item_id"].duplicated().any():
        raise ValueError("order_item_id is not unique in the shared loader output.")

    # Saturday-Friday week, with Friday as the period-ending date.
    df["week_ending_friday"] = (
        df["order_date"].dt.to_period("W-FRI").dt.end_time.dt.normalize()
    )

    return df


# --------------------------------------------------
# 3. LOAD HIGH/LOW WEEK DEFINITIONS
# --------------------------------------------------

def load_extreme_weeks():
    if not EXTREMES_FILE.exists():
        raise FileNotFoundError(
            f"Missing file: {EXTREMES_FILE}\n"
            "Run sales_forecasting_weekly_revenue_drivers.py first."
        )

    extremes = pd.read_csv(
        EXTREMES_FILE,
        parse_dates=["week_start_saturday", "week_ending_friday"],
    )

    required = {
        "revenue_rank",
        "week_ending_friday",
        "weekly_revenue",
    }
    missing = required.difference(extremes.columns)
    if missing:
        raise ValueError(f"Extremes file is missing columns: {sorted(missing)}")

    return extremes


# --------------------------------------------------
# 4. ORDER-LEVEL DECOMPOSITION
# --------------------------------------------------

def build_order_level(df, extremes):
    selected = extremes[
        ["revenue_rank", "week_start_saturday", "week_ending_friday", "weekly_revenue"]
    ].drop_duplicates()

    merged = df.merge(
        selected,
        on="week_ending_friday",
        how="inner",
        validate="many_to_one",
    )

    # Reconstruct each order from its item rows.
    order_group = [
        "revenue_rank",
        "week_start_saturday",
        "week_ending_friday",
        "order_id",
        "order_number",
        "order_date",
        "branch_name",
        "staff_name",
    ]

    orders = (
        merged.groupby(order_group, dropna=False)
        .agg(
            order_revenue=("estimated_sales", "sum"),
            order_cost=("purchase_cost", "sum"),
            order_gross_profit=("gross_profit", "sum"),
            item_lines=("order_item_id", "nunique"),
            units=("quantity", "sum"),
            distinct_products=("product_id", "nunique"),
        )
        .reset_index()
    )

    orders["order_gross_margin_pct"] = np.where(
        orders["order_revenue"] != 0,
        orders["order_gross_profit"] / orders["order_revenue"] * 100,
        np.nan,
    )

    orders = orders.sort_values(
        ["revenue_rank", "week_ending_friday", "order_revenue"],
        ascending=[True, True, False],
    )
    return orders, merged


# --------------------------------------------------
# 5. PRODUCT / CATEGORY MIX
# --------------------------------------------------

def build_product_mix(merged):
    product_group = [
        "revenue_rank",
        "week_start_saturday",
        "week_ending_friday",
        "category",
        "brand",
        "product_id",
        "sku",
        "model_name",
    ]

    products = (
        merged.groupby(product_group, dropna=False)
        .agg(
            product_revenue=("estimated_sales", "sum"),
            product_cost=("purchase_cost", "sum"),
            product_gross_profit=("gross_profit", "sum"),
            units_sold=("quantity", "sum"),
            order_count=("order_id", "nunique"),
            item_lines=("order_item_id", "nunique"),
        )
        .reset_index()
    )

    week_totals = (
        products.groupby(
            ["revenue_rank", "week_ending_friday"]
        )["product_revenue"]
        .sum()
        .rename("week_revenue_from_products")
        .reset_index()
    )

    products = products.merge(
        week_totals,
        on=["revenue_rank", "week_ending_friday"],
        how="left",
        validate="many_to_one",
    )

    products["revenue_share_pct"] = np.where(
        products["week_revenue_from_products"] != 0,
        products["product_revenue"]
        / products["week_revenue_from_products"] * 100,
        np.nan,
    )

    return products.sort_values(
        ["revenue_rank", "week_ending_friday", "product_revenue"],
        ascending=[True, True, False],
    )


# --------------------------------------------------
# 6. SUMMARY AND RECONCILIATION
# --------------------------------------------------

def build_week_summary(orders, products, extremes):
    order_summary = (
        orders.groupby(
            ["revenue_rank", "week_start_saturday", "week_ending_friday"],
            dropna=False,
        )
        .agg(
            order_count=("order_id", "nunique"),
            total_order_revenue=("order_revenue", "sum"),
            average_order_value=("order_revenue", "mean"),
            median_order_value=("order_revenue", "median"),
            order_revenue_std=("order_revenue", "std"),
            total_units=("units", "sum"),
            average_units_per_order=("units", "mean"),
            average_item_lines_per_order=("item_lines", "mean"),
            distinct_products=("distinct_products", "sum"),
        )
        .reset_index()
    )

    product_summary = (
        products.groupby(
            ["revenue_rank", "week_ending_friday"],
            dropna=False,
        )
        .agg(
            product_revenue=("product_revenue", "sum"),
            product_cost=("product_cost", "sum"),
            product_gross_profit=("product_gross_profit", "sum"),
            category_count=("category", "nunique"),
            brand_count=("brand", "nunique"),
        )
        .reset_index()
    )

    result = order_summary.merge(
        product_summary,
        on=["revenue_rank", "week_ending_friday"],
        how="left",
        validate="one_to_one",
    )

    result = result.merge(
        extremes[
            ["week_ending_friday", "weekly_revenue"]
        ].drop_duplicates(),
        on="week_ending_friday",
        how="left",
        validate="one_to_one",
    )

    result["revenue_reconciliation_difference"] = (
        result["total_order_revenue"] - result["weekly_revenue"]
    )

    return result.sort_values(["revenue_rank", "week_ending_friday"])


# --------------------------------------------------
# 7. CHART
# --------------------------------------------------

def create_composition_chart(summary):
    ordered = summary.sort_values(
        ["week_ending_friday", "revenue_rank"]
    ).copy()

    labels = [
        f"{row.week_ending_friday:%Y-%m-%d}\n{row.revenue_rank}"
        for row in ordered.itertuples()
    ]

    fig, ax = plt.subplots(figsize=(15, 7))
    ax.bar(labels, ordered["total_order_revenue"], label="Order-level revenue")
    ax.set_title("Revenue in Highest- and Lowest-Revenue Weeks")
    ax.set_xlabel("Week ending Friday")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", labelrotation=75)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHART_FILE, dpi=150)
    plt.close(fig)


# --------------------------------------------------
# 8. MAIN
# --------------------------------------------------

def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    items = load_order_items()
    extremes = load_extreme_weeks()

    orders, selected_item_rows = build_order_level(items, extremes)
    products = build_product_mix(selected_item_rows)
    summary = build_week_summary(orders, products, extremes)

    orders.to_csv(ORDERS_FILE, index=False)
    products.to_csv(PRODUCTS_FILE, index=False)
    summary.to_csv(WEEK_SUMMARY_FILE, index=False)
    create_composition_chart(summary)

    print("\nWEEKLY ORDER-LEVEL REVENUE DECOMPOSITION")
    print("=" * 78)
    print(f"Fulfilled order-item rows in source: {len(items):,}")
    print(f"Selected extreme weeks: {len(extremes):,}")
    print(f"Selected order-item rows: {len(selected_item_rows):,}")
    print(f"Selected distinct orders: {orders['order_id'].nunique():,}")

    print("\nEXTREME WEEK SUMMARY")
    print("-" * 78)
    display_columns = [
        "revenue_rank",
        "week_ending_friday",
        "weekly_revenue",
        "order_count",
        "average_order_value",
        "median_order_value",
        "total_units",
        "average_units_per_order",
        "distinct_products",
        "category_count",
        "brand_count",
        "revenue_reconciliation_difference",
    ]
    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:,.2f}",
        )
    )

    max_difference = summary["revenue_reconciliation_difference"].abs().max()
    print(f"\nMaximum revenue reconciliation difference: {max_difference:,.6f}")

    print("\nSAVED FILES")
    for path in [ORDERS_FILE, PRODUCTS_FILE, WEEK_SUMMARY_FILE, CHART_FILE]:
        print(path)

    print(
        "\nScope note: This analysis uses fulfilled order items and estimated_sales "
        "after discounts, before tax, matching the existing forecasting dataset. "
        "It describes historical composition; it does not establish causal drivers."
    )


if __name__ == "__main__":
    main()
