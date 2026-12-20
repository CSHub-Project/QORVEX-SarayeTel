
import sqlite3
import pandas as pd
from pathlib import Path


DB_PATH = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "sales"
    / "sarayetel.db"
)


def load_profitability_data():

    query = """
    SELECT
        o.order_id,
        o.customer_id,
        o.order_date,
        p.product_id,
        p.category,
        p.brand,
        p.model_name,
        p.price AS selling_price,
        pc.purchase_cost

    FROM orders o

    JOIN products p
        ON o.product_id = p.product_id

    JOIN product_costs pc
        ON p.product_id = pc.product_id
    """

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)

    return df


def calculate_profitability(df):

    df["gross_profit"] = (
        df["selling_price"] - df["purchase_cost"]
    )

    df["gross_margin"] = (
        df["gross_profit"] / df["selling_price"] * 100
    )

    return df


def main():

    df = load_profitability_data()
    df = calculate_profitability(df)

    print("\nOVERALL PROFITABILITY")
    print("=" * 50)

    total_revenue = df["selling_price"].sum()
    total_cost = df["purchase_cost"].sum()
    total_profit = df["gross_profit"].sum()

    overall_margin = (
        total_profit / total_revenue * 100
    )

    print(f"Total Revenue: {total_revenue:,.0f}")
    print(f"Total Cost: {total_cost:,.0f}")
    print(f"Gross Profit: {total_profit:,.0f}")
    print(f"Gross Margin: {overall_margin:.2f}%")

    print("\nPROFITABILITY BY CATEGORY")
    print("=" * 50)

    category_analysis = (
        df.groupby("category")
        .agg(
            total_revenue=("selling_price", "sum"),
            total_cost=("purchase_cost", "sum"),
            gross_profit=("gross_profit", "sum"),
            total_orders=("order_id", "count")
        )
    )

    category_analysis["gross_margin"] = (
        category_analysis["gross_profit"]
        / category_analysis["total_revenue"] * 100
    )

    print(
        category_analysis
        .sort_values("gross_profit", ascending=False)
        .round(2)
        .to_string()
    )

    print("\nPROFITABILITY BY BRAND")
    print("=" * 50)

    brand_analysis = (
        df.groupby("brand")
        .agg(
            total_revenue=("selling_price", "sum"),
            total_cost=("purchase_cost", "sum"),
            gross_profit=("gross_profit", "sum"),
            total_orders=("order_id", "count")
        )
    )

    brand_analysis["gross_margin"] = (
        brand_analysis["gross_profit"]
        / brand_analysis["total_revenue"] * 100
    )

    print(
        brand_analysis
        .sort_values("gross_profit", ascending=False)
        .round(2)
        .to_string()
    )

    print("\nTOP 10 PRODUCTS BY GROSS PROFIT")
    print("=" * 50)

    product_analysis = (
        df.groupby(["product_id", "brand", "model_name"])
        .agg(
            total_revenue=("selling_price", "sum"),
            total_cost=("purchase_cost", "sum"),
            gross_profit=("gross_profit", "sum"),
            total_orders=("order_id", "count")
        )
    )

    product_analysis["gross_margin"] = (
        product_analysis["gross_profit"]
        / product_analysis["total_revenue"] * 100
    )

    print(
        product_analysis
        .sort_values("gross_profit", ascending=False)
        .head(10)
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
