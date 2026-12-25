
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

def prepare_sales_data(
    start_date=None,
    end_date=None,
    order_statuses=None,
):
    """Load and prepare sales data at order-item grain."""

    df = load_sales_data(
        start_date=start_date,
        end_date=end_date,
        order_statuses=order_statuses,
    )

    if df.empty:
        return df.copy()

    required_columns = [
        "order_id",
        "order_date",
        "estimated_sales",
        "gross_profit",
        "quantity",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.copy()

    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="coerce",
    )

    df = df.dropna(subset=["order_date"])

    df["date"] = df["order_date"].dt.normalize()
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.month
    df["year_month"] = (
        df["order_date"].dt.to_period("M")
    )
    df["year_week"] = (
        df["order_date"].dt.to_period("W-SUN")
    )

    if "customer_id" not in df.columns:
        df["customer_id"] = pd.NA

    if "estimated_sales" not in df.columns:
        df["estimated_sales"] = 0

    if "gross_profit" not in df.columns:
        df["gross_profit"] = 0

    if "quantity" not in df.columns:
        df["quantity"] = 0

    return df


# --------------------------------------------------
# COMMON AGGREGATION
# --------------------------------------------------

def _aggregate_trend(df, period_column):
    """Aggregate order-item rows into time periods."""

    if df.empty:
        return pd.DataFrame(
            columns=[
                period_column,
                "total_orders",
                "total_revenue",
                "gross_profit",
                "units_sold",
                "unique_customers",
            ]
        )

    result = (
        df.groupby(period_column)
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum"),
            gross_profit=("gross_profit", "sum"),
            units_sold=("quantity", "sum"),
            unique_customers=("customer_id", "nunique"),
        )
        .reset_index()
        .sort_values(period_column)
        .reset_index(drop=True)
    )

    result["average_order_value"] = (
        result["total_revenue"]
        .div(result["total_orders"].replace(0, pd.NA))
        .fillna(0)
    )

    return result


# --------------------------------------------------
# DAILY TRENDS
# --------------------------------------------------

def calculate_daily_trends(df):
    return _aggregate_trend(df, "date")


# --------------------------------------------------
# WEEKLY TRENDS
# --------------------------------------------------

def calculate_weekly_trends(df):
    result = _aggregate_trend(df, "year_week")

    if result.empty:
        return result

    result["year_week"] = (
        result["year_week"].astype(str)
    )

    return result


# --------------------------------------------------
# MONTHLY TRENDS
# --------------------------------------------------

def calculate_monthly_trends(df, start_date=None, end_date=None):
    """Calculate monthly trends, MoM growth for complete months, and
    same-period growth for the final incomplete month.

    For an incomplete final month (e.g. Dec 1-2), the same-period metric
    compares its available dates with the equivalent day range in the
    previous month (Nov 1-2). It does not compare a partial month with a
    complete previous month.
    """
    monthly = _aggregate_trend(df, "year_month")
    if monthly.empty:
        return monthly

    monthly = monthly.copy()

    if start_date is None:
        start_date = pd.to_datetime(df["order_date"]).min()
    if end_date is None:
        end_date = pd.to_datetime(df["order_date"]).max()

    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if start_ts > end_ts:
        raise ValueError("start_date cannot be later than end_date")

    periods = monthly["year_month"].map(
        lambda value: value if isinstance(value, pd.Period)
        else pd.Period(value, freq="M")
    )
    month_starts = periods.map(lambda p: p.start_time.normalize())
    month_ends = periods.map(lambda p: p.end_time.normalize())

    complete_month = (month_starts >= start_ts) & (month_ends <= end_ts)
    previous_periods = periods.shift(1)
    consecutive_months = periods == (previous_periods + 1)
    comparable_months = (
        complete_month
        & complete_month.shift(1, fill_value=False)
        & consecutive_months
    )

    metric_pairs = [
        ("total_revenue", "revenue_growth_pct"),
        ("total_orders", "orders_growth_pct"),
        ("units_sold", "units_growth_pct"),
    ]

    for source_column, output_column in metric_pairs:
        previous_values = monthly[source_column].shift(1)
        growth = (
            (monthly[source_column] - previous_values)
            .div(previous_values.where(previous_values.ne(0)))
            * 100
        )
        monthly[output_column] = growth.where(comparable_months)

    monthly["period_status"] = [
        "Complete" if is_complete else "Partial"
        for is_complete in complete_month
    ]

    # Same-period comparison is meaningful for the final partial month only,
    # provided the selected range includes the first day of both months.
    for column in [
        "same_period_revenue_growth_pct",
        "same_period_orders_growth_pct",
        "same_period_units_growth_pct",
    ]:
        monthly[column] = pd.NA

    final_period = pd.Period(end_ts, freq="M")
    final_mask = periods == final_period
    if (
        final_mask.any()
        and end_ts < final_period.end_time.normalize()
        and start_ts <= final_period.start_time.normalize()
    ):
        previous_period = final_period - 1
        current_start = final_period.start_time.normalize()
        current_end = end_ts

        previous_start = previous_period.start_time.normalize()
        previous_end_day = min(
            end_ts.day,
            previous_period.days_in_month,
        )
        previous_end = previous_start + pd.Timedelta(days=previous_end_day - 1)

        dates = pd.to_datetime(df["order_date"]).dt.normalize()
        current_slice = df.loc[
            dates.between(current_start, current_end)
        ]
        previous_slice = df.loc[
            dates.between(previous_start, previous_end)
        ]

        current_values = {
            "total_revenue": current_slice["estimated_sales"].sum(),
            "total_orders": current_slice["order_id"].nunique(),
            "units_sold": current_slice["quantity"].sum(),
        }
        previous_values = {
            "total_revenue": previous_slice["estimated_sales"].sum(),
            "total_orders": previous_slice["order_id"].nunique(),
            "units_sold": previous_slice["quantity"].sum(),
        }

        for source_column, output_column in [
            ("total_revenue", "same_period_revenue_growth_pct"),
            ("total_orders", "same_period_orders_growth_pct"),
            ("units_sold", "same_period_units_growth_pct"),
        ]:
            previous_value = previous_values[source_column]
            if previous_value:
                value = (
                    (current_values[source_column] - previous_value)
                    / previous_value
                    * 100
                )
                monthly.loc[final_mask, output_column] = value

    monthly["year_month"] = periods.astype(str)
    return monthly


# --------------------------------------------------
# CATEGORY TRENDS
# --------------------------------------------------

def calculate_category_trends(df):
    if df.empty or "category" not in df.columns:
        return pd.DataFrame()

    result = (
        df.groupby(
            ["year_month", "category"],
            dropna=False,
        )
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum"),
            gross_profit=("gross_profit", "sum"),
            units_sold=("quantity", "sum"),
        )
        .reset_index()
        .sort_values(["year_month", "category"])
    )

    result["year_month"] = (
        result["year_month"].astype(str)
    )

    return result


# --------------------------------------------------
# BRAND TRENDS
# --------------------------------------------------

def calculate_brand_trends(df):
    if df.empty or "brand" not in df.columns:
        return pd.DataFrame()

    result = (
        df.groupby(
            ["year_month", "brand"],
            dropna=False,
        )
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum"),
            gross_profit=("gross_profit", "sum"),
            units_sold=("quantity", "sum"),
        )
        .reset_index()
        .sort_values(["year_month", "brand"])
    )

    result["year_month"] = (
        result["year_month"].astype(str)
    )

    return result


# --------------------------------------------------
# BRANCH TRENDS
# --------------------------------------------------

def calculate_branch_trends(df):
    if df.empty or "branch_name" not in df.columns:
        return pd.DataFrame()

    result = (
        df.groupby(
            ["year_month", "branch_name"],
            dropna=False,
        )
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum"),
            gross_profit=("gross_profit", "sum"),
            units_sold=("quantity", "sum"),
        )
        .reset_index()
        .sort_values(["year_month", "branch_name"])
    )

    result["year_month"] = (
        result["year_month"].astype(str)
    )

    return result


# --------------------------------------------------
# SALES CHANNEL TRENDS
# --------------------------------------------------

def calculate_channel_trends(df):
    if df.empty or "sales_channel" not in df.columns:
        return pd.DataFrame()

    result = (
        df.groupby(
            ["year_month", "sales_channel"],
            dropna=False,
        )
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("estimated_sales", "sum"),
            gross_profit=("gross_profit", "sum"),
            units_sold=("quantity", "sum"),
        )
        .reset_index()
        .sort_values(["year_month", "sales_channel"])
    )

    result["year_month"] = (
        result["year_month"].astype(str)
    )

    return result


# --------------------------------------------------
# OVERALL SALES SUMMARY
# --------------------------------------------------

def calculate_sales_summary(df):
    if df.empty:
        return {
            "total_orders": 0,
            "total_revenue": 0,
            "gross_profit": 0,
            "units_sold": 0,
            "unique_customers": 0,
            "average_order_value": 0,
        }

    total_orders = int(df["order_id"].nunique())
    total_revenue = float(df["estimated_sales"].sum())
    gross_profit = float(df["gross_profit"].sum())
    units_sold = float(df["quantity"].sum())
    unique_customers = int(df["customer_id"].nunique())

    average_order_value = (
        total_revenue / total_orders
        if total_orders > 0 else 0
    )

    return {
        "total_orders": total_orders,
        "total_revenue": total_revenue,
        "gross_profit": gross_profit,
        "units_sold": units_sold,
        "unique_customers": unique_customers,
        "average_order_value": average_order_value,
    }


# --------------------------------------------------
# REPORT EXPORT
# --------------------------------------------------

def export_trend_reports(df):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = {
        "daily_sales_trends.csv": calculate_daily_trends(df),
        "weekly_sales_trends.csv": calculate_weekly_trends(df),
        "monthly_sales_trends.csv": calculate_monthly_trends(df),
        "category_sales_trends.csv": calculate_category_trends(df),
        "brand_sales_trends.csv": calculate_brand_trends(df),
        "branch_sales_trends.csv": calculate_branch_trends(df),
        "channel_sales_trends.csv": calculate_channel_trends(df),
    }

    for filename, report in reports.items():
        report.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    return reports


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():
    df = prepare_sales_data()

    if df.empty:
        print("No sales data available.")
        return

    summary = calculate_sales_summary(df)
    reports = export_trend_reports(df)

    print("\nOVERALL SALES TREND SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:,.2f}")
        else:
            print(f"{key}: {value:,}")

    print("\nMONTHLY SALES TRENDS")
    print("=" * 100)

    print(
        reports["monthly_sales_trends.csv"].to_string(
            index=False
        )
    )

    print("\nREPORTS SAVED TO:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
