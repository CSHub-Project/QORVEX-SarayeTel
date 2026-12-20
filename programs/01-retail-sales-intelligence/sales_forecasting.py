
from pathlib import Path
import sys

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD AND AGGREGATE DAILY SALES
# --------------------------------------------------

def prepare_daily_sales():

    df = load_sales_data()

    df["order_date"] = pd.to_datetime(df["order_date"])

    daily_sales = (
        df.groupby(df["order_date"].dt.normalize())
        .agg(
            daily_revenue=("estimated_sales", "sum"),
            daily_orders=("order_id", "nunique"),
            unique_customers=("customer_id", "nunique")
        )
        .reset_index()
        .rename(columns={"order_date": "date"})
    )

    # Create a continuous daily date index
    full_date_range = pd.date_range(
        start=daily_sales["date"].min(),
        end=daily_sales["date"].max(),
        freq="D"
    )

    daily_sales = (
        daily_sales.set_index("date")
        .reindex(full_date_range)
        .rename_axis("date")
        .reset_index()
    )

    # Days without recorded sales are treated as zero-sales days
    numeric_columns = [
        "daily_revenue",
        "daily_orders",
        "unique_customers"
    ]

    daily_sales[numeric_columns] = (
        daily_sales[numeric_columns].fillna(0)
    )

    daily_sales[numeric_columns] = (
        daily_sales[numeric_columns].astype(int)
        if "daily_orders" in numeric_columns
        else daily_sales[numeric_columns]
    )

    daily_sales["daily_revenue"] = (
        daily_sales["daily_revenue"].astype(float)
    )

    return daily_sales


# --------------------------------------------------
# DATASET INSPECTION
# --------------------------------------------------

def inspect_daily_sales(df):

    print("\nDAILY SALES DATASET OVERVIEW")
    print("=" * 65)

    print(f"Number of observations: {len(df):,}")
    print(f"Start date: {df['date'].min().date()}")
    print(f"End date: {df['date'].max().date()}")

    print("\nMISSING VALUES")
    print("-" * 65)
    print(df.isnull().sum())

    print("\nDAILY REVENUE STATISTICS")
    print("-" * 65)
    print(df["daily_revenue"].describe().to_string())

    print("\nDAILY ORDER STATISTICS")
    print("-" * 65)
    print(df["daily_orders"].describe().to_string())

    print("\nZERO-SALES DAYS")
    print("-" * 65)
    print(
        f"Days with zero revenue: "
        f"{(df['daily_revenue'] == 0).sum()}"
    )

    print("\nFIRST 10 RECORDS")
    print("-" * 65)
    print(df.head(10).to_string(index=False))

    print("\nLAST 10 RECORDS")
    print("-" * 65)
    print(df.tail(10).to_string(index=False))


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    daily_sales = prepare_daily_sales()

    inspect_daily_sales(daily_sales)

    output_path = OUTPUT_DIR / "daily_sales_dataset.csv"

    daily_sales.to_csv(
        output_path,
        index=False
    )

    print("\nDATASET SAVED TO:")
    print(output_path)


if __name__ == "__main__":
    main()
