from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

DAILY_SALES_COLUMNS = [
    "date",
    "daily_revenue",
    "daily_orders",
    "unique_customers",
]


def prepare_daily_sales(
    order_statuses=None,
    start_date=None,
    end_date=None,
):
    """
    Prepare a continuous daily sales time series from order-item data.

    By default, only fulfilled orders are treated as realized sales.
    Dates with no fulfilled sales inside the observed date range are
    represented as zero-sales days.
    """
    if order_statuses is None:
        order_statuses = ["fulfilled"]

    if not order_statuses:
        raise ValueError(
            "order_statuses cannot be empty. "
            "Pass ['fulfilled'] for realized sales."
        )

    df = load_sales_data(
        start_date=start_date,
        end_date=end_date,
        order_statuses=order_statuses,
    )

    if not isinstance(df, pd.DataFrame):
        raise TypeError("load_sales_data() must return a pandas DataFrame.")

    if df.empty:
        return pd.DataFrame(columns=DAILY_SALES_COLUMNS)

    required_columns = [
        "order_id",
        "order_date",
        "estimated_sales",
    ]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Sales data is missing required columns: {missing_columns}"
        )

    data = df.copy()
    data["order_date"] = pd.to_datetime(
        data["order_date"],
        errors="coerce",
    )
    data = data.dropna(subset=["order_date", "order_id"])

    if data.empty:
        return pd.DataFrame(columns=DAILY_SALES_COLUMNS)

    # The forecasting target is realized net sales after discounts and
    # before tax, consistent with the shared data loader.
    data["estimated_sales"] = pd.to_numeric(
        data["estimated_sales"],
        errors="coerce",
    )
    if data["estimated_sales"].isna().any():
        raise ValueError(
            "estimated_sales contains missing or non-numeric values."
        )

    if not np.isfinite(data["estimated_sales"].to_numpy(dtype=float)).all():
        raise ValueError("estimated_sales contains infinite values.")

    if "customer_id" not in data.columns:
        data["customer_id"] = pd.NA

    # A single daily target series cannot combine different currencies.
    if "currency_code" in data.columns:
        currencies = (
            data["currency_code"]
            .dropna()
            .astype(str)
            .str.upper()
            .unique()
        )
        if len(currencies) > 1:
            raise ValueError(
                "Sales forecasting requires one currency at a time; "
                f"found: {sorted(currencies.tolist())}"
            )

    data["date"] = data["order_date"].dt.normalize()

    daily_sales = (
        data.groupby("date", as_index=False)
        .agg(
            daily_revenue=("estimated_sales", "sum"),
            daily_orders=("order_id", "nunique"),
            unique_customers=("customer_id", "nunique"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Reindex to a continuous daily calendar. A missing date within the
    # observed period is treated as a zero-sales day, not as missing data.
    full_date_range = pd.date_range(
        start=daily_sales["date"].min(),
        end=daily_sales["date"].max(),
        freq="D",
    )

    daily_sales = (
        daily_sales.set_index("date")
        .reindex(full_date_range)
        .rename_axis("date")
        .reset_index()
    )

    count_columns = ["daily_orders", "unique_customers"]
    daily_sales[count_columns] = (
        daily_sales[count_columns].fillna(0).astype("int64")
    )
    daily_sales["daily_revenue"] = (
        pd.to_numeric(daily_sales["daily_revenue"], errors="coerce")
        .fillna(0.0)
        .astype(float)
    )

    return daily_sales[DAILY_SALES_COLUMNS]


def inspect_daily_sales(df):
    """Print a concise quality and distribution report."""
    if df.empty:
        print("No daily sales data available for the selected criteria.")
        return

    print("\\nDAILY SALES DATASET OVERVIEW")
    print("=" * 65)
    print(f"Number of observations: {len(df):,}")
    print(f"Start date: {df['date'].min().date()}")
    print(f"End date: {df['date'].max().date()}")

    print("\\nDATA QUALITY")
    print("-" * 65)
    print(f"Duplicate dates: {df['date'].duplicated().sum():,}")
    print(f"Missing values: {int(df.isna().sum().sum()):,}")
    print(f"Negative-revenue days: {(df['daily_revenue'] < 0).sum():,}")
    print(f"Zero-sales days: {(df['daily_revenue'] == 0).sum():,}")

    print("\\nDAILY REVENUE STATISTICS")
    print("-" * 65)
    print(df["daily_revenue"].describe().to_string())

    print("\\nDAILY ORDER STATISTICS")
    print("-" * 65)
    print(df["daily_orders"].describe().to_string())

    print("\\nFIRST 10 RECORDS")
    print("-" * 65)
    print(df.head(10).to_string(index=False))

    print("\\nLAST 10 RECORDS")
    print("-" * 65)
    print(df.tail(10).to_string(index=False))


def main():
    daily_sales = prepare_daily_sales()

    if daily_sales.empty:
        print("No fulfilled sales records are available.")
        return

    inspect_daily_sales(daily_sales)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "daily_sales_dataset.csv"
    daily_sales.to_csv(output_path, index=False)

    print("\\nDATASET SAVED TO:")
    print(output_path)


if __name__ == "__main__":
    main()
