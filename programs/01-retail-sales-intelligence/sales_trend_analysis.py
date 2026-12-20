
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# LOAD AND PREPARE DATA
# --------------------------------------------------

def prepare_sales_data():

    df = load_sales_data()

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    df["date"] = df["order_date"].dt.date

    df["year"] = df["order_date"].dt.year

    df["month"] = df["order_date"].dt.month

    df["year_month"] = (
        df["order_date"].dt.to_period("M")
    )

    return df


# --------------------------------------------------
# DAILY SALES ANALYSIS
# --------------------------------------------------

def calculate_daily_trends(df):

    daily = (
        df.groupby("date")
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum"),
            unique_customers=("customer_id", "nunique")
        )
        .reset_index()
    )

    daily["average_order_value"] = (
        daily["total_revenue"]
        / daily["total_orders"]
    )

    return daily


# --------------------------------------------------
# MONTHLY SALES ANALYSIS
# --------------------------------------------------

def calculate_monthly_trends(df):

    monthly = (
        df.groupby("year_month")
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum"),
            unique_customers=("customer_id", "nunique")
        )
        .reset_index()
        .sort_values("year_month")
        .reset_index(drop=True)
    )

    # Calculate average order value
    monthly["average_order_value"] = (
        monthly["total_revenue"]
        / monthly["total_orders"]
    )

    # Identify incomplete boundary months
    min_date = df["order_date"].min().date()
    max_date = df["order_date"].max().date()

    first_month = df["order_date"].min().to_period("M")
    last_month = df["order_date"].max().to_period("M")

    first_month_is_complete = (
        min_date == first_month.start_time.date()
    )

    last_month_is_complete = (
        max_date == last_month.end_time.date()
    )

    monthly["is_complete_month"] = True

    if not first_month_is_complete:
        monthly.loc[
            monthly["year_month"] == first_month,
            "is_complete_month"
        ] = False

    if not last_month_is_complete:
        monthly.loc[
            monthly["year_month"] == last_month,
            "is_complete_month"
        ] = False

    # Calculate month-over-month growth
    revenue_growth = (
        monthly["total_revenue"].pct_change(fill_method=None)
        * 100
    )

    orders_growth = (
        monthly["total_orders"].pct_change(fill_method=None)
        * 100
    )

    # Growth is valid only when both consecutive months
    # are complete
    comparable_months = (
        monthly["is_complete_month"]
        & monthly["is_complete_month"].shift(
            1,
            fill_value=False
        )
    )

    monthly["revenue_growth_pct"] = (
        revenue_growth.where(comparable_months)
    )

    monthly["orders_growth_pct"] = (
        orders_growth.where(comparable_months)
    )

    # Convert Period to string for CSV output
    monthly["year_month"] = (
        monthly["year_month"].astype(str)
    )

    # Remove internal validation column
    monthly = monthly.drop(
        columns=["is_complete_month"]
    )

    return monthly


# --------------------------------------------------
# CATEGORY SALES TRENDS
# --------------------------------------------------

def calculate_category_trends(df):

    category_monthly = (
        df.groupby(
            ["year_month", "category"]
        )
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum")
        )
        .reset_index()
        .sort_values(["year_month", "category"])
    )

    category_monthly["year_month"] = (
        category_monthly["year_month"].astype(str)
    )

    return category_monthly


# --------------------------------------------------
# BRAND SALES TRENDS
# --------------------------------------------------

def calculate_brand_trends(df):

    brand_monthly = (
        df.groupby(
            ["year_month", "brand"]
        )
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum")
        )
        .reset_index()
        .sort_values(["year_month", "brand"])
    )

    brand_monthly["year_month"] = (
        brand_monthly["year_month"].astype(str)
    )

    return brand_monthly


# --------------------------------------------------
# OVERALL SALES SUMMARY
# --------------------------------------------------

def calculate_sales_summary(df):

    total_orders = df["order_id"].nunique()

    total_revenue = df["estimated_sales"].sum()

    unique_customers = df["customer_id"].nunique()

    average_order_value = (
        total_revenue / total_orders
        if total_orders > 0 else 0
    )

    return {
        "total_orders": total_orders,
        "total_revenue": total_revenue,
        "unique_customers": unique_customers,
        "average_order_value": average_order_value
    }


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    df = prepare_sales_data()

    daily = calculate_daily_trends(df)

    monthly = calculate_monthly_trends(df)

    category_monthly = calculate_category_trends(df)

    brand_monthly = calculate_brand_trends(df)

    summary = calculate_sales_summary(df)

    # Save reports
    daily.to_csv(
        OUTPUT_DIR / "daily_sales_trends.csv",
        index=False
    )

    monthly.to_csv(
        OUTPUT_DIR / "monthly_sales_trends.csv",
        index=False
    )

    category_monthly.to_csv(
        OUTPUT_DIR / "category_sales_trends.csv",
        index=False
    )

    brand_monthly.to_csv(
        OUTPUT_DIR / "brand_sales_trends.csv",
        index=False
    )

    # Display summary
    print("\nOVERALL SALES SUMMARY")
    print("=" * 60)

    for key, value in summary.items():

        if key in ["total_revenue", "average_order_value"]:
            print(f"{key}: {value:,.2f}")
        else:
            print(f"{key}: {value:,}")

    print("\nMONTHLY SALES TRENDS")
    print("=" * 120)

    print(
        monthly.to_string(index=False)
    )

    print("\nREPORTS SAVED TO:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
