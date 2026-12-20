
import sys
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data

DB_PATH = PROJECT_ROOT / "datasets" / "sales" / "sarayetel.db"


def load_branch_staff_data():

    # Load sales and product information
    sales = load_sales_data()

    # Load branch, staff and product cost information
    with sqlite3.connect(DB_PATH) as conn:

        assignments = pd.read_sql_query("""
            SELECT
                oa.order_id,
                b.branch_id,
                b.branch_name,
                b.city,
                s.staff_id,
                s.staff_name
            FROM order_assignments oa
            JOIN branches b
                ON oa.branch_id = b.branch_id
            JOIN sales_staff s
                ON oa.staff_id = s.staff_id
        """, conn)

        costs = pd.read_sql_query("""
            SELECT
                product_id,
                purchase_cost
            FROM product_costs
        """, conn)

    # Combine datasets
    df = sales.merge(
        assignments,
        on="order_id",
        how="inner",
        validate="one_to_one"
    )

    df = df.merge(
        costs,
        on="product_id",
        how="left",
        validate="many_to_one"
    )

    if df["purchase_cost"].isna().any():
        raise ValueError("Some products have no purchase cost.")

    # Calculate financial metrics
    df["estimated_revenue"] = df["price"]
    df["estimated_cost"] = df["purchase_cost"]
    df["gross_profit"] = (
        df["estimated_revenue"] - df["estimated_cost"]
    )

    if (df["gross_profit"] < 0).any():
        raise ValueError("Negative gross profit detected.")

    return df


def calculate_performance(df, group_columns):

    result = (
        df.groupby(group_columns)
        .agg(
            total_orders=("order_id", "nunique"),
            units_sold=("product_id", "count"),
            unique_customers=("customer_id", "nunique"),
            revenue=("estimated_revenue", "sum"),
            total_cost=("estimated_cost", "sum"),
            gross_profit=("gross_profit", "sum")
        )
        .reset_index()
    )

    result["gross_margin"] = (
        result["gross_profit"] / result["revenue"] * 100
    )

    result["revenue_share"] = (
        result["revenue"] / result["revenue"].sum() * 100
    )

    result["profit_share"] = (
        result["gross_profit"] /
        result["gross_profit"].sum() * 100
    )

    return result


def display_report(title, df, sort_by):

    print(f"\n{title}")
    print("=" * 110)

    result = df.sort_values(
        sort_by,
        ascending=False
    )

    print(
        result.to_string(
            index=False,
            formatters={
                "revenue": "{:,.0f}".format,
                "total_cost": "{:,.0f}".format,
                "gross_profit": "{:,.0f}".format,
                "gross_margin": "{:.2f}%".format,
                "revenue_share": "{:.2f}%".format,
                "profit_share": "{:.2f}%".format
            }
        )
    )


def main():

    df = load_branch_staff_data()

    branch_performance = calculate_performance(
        df,
        ["branch_id", "branch_name", "city"]
    )

    staff_performance = calculate_performance(
        df,
        ["staff_id", "staff_name", "branch_name"]
    )

    # Overall performance
    total_revenue = df["estimated_revenue"].sum()
    total_cost = df["estimated_cost"].sum()
    total_profit = df["gross_profit"].sum()

    print("\nOVERALL PERFORMANCE")
    print("=" * 60)

    print(f"Total orders: {df['order_id'].nunique():,}")
    print(f"Total units sold: {len(df):,}")
    print(f"Total revenue: {total_revenue:,.0f}")
    print(f"Total cost: {total_cost:,.0f}")
    print(f"Gross profit: {total_profit:,.0f}")
    print(
        f"Gross margin: "
        f"{total_profit / total_revenue * 100:.2f}%"
    )

    # Branch performance
    display_report(
        "BRANCH PERFORMANCE",
        branch_performance,
        "gross_profit"
    )

    # Staff performance
    display_report(
        "SALES STAFF PERFORMANCE",
        staff_performance,
        "gross_profit"
    )

    # Save reports
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    branch_performance.to_csv(
        output_dir / "branch_performance.csv",
        index=False
    )

    staff_performance.to_csv(
        output_dir / "staff_performance.csv",
        index=False
    )

    print(f"\nReports saved to: {output_dir}")


if __name__ == "__main__":
    main()
