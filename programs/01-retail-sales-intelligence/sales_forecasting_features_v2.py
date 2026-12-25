
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from sales_forecasting import prepare_daily_sales


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs"
FEATURES_DIR = OUTPUT_DIR / "program_06_sales_forecasting" / "features"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FEATURE ENGINEERING V2
# --------------------------------------------------

def create_features_v2(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # Calendar features
    df["day_of_week"] = df["date"].dt.day_of_week
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month

    # Iranian weekend: Thursday and Friday
    df["is_weekend"] = (
        df["day_of_week"].isin([3, 4])
    ).astype(int)

    # Cyclical day-of-year features
    day_of_year = df["date"].dt.day_of_year

    df["day_sin"] = np.sin(
        2 * np.pi * day_of_year / 365.25
    )

    df["day_cos"] = np.cos(
        2 * np.pi * day_of_year / 365.25
    )

    # Lag features
    df["lag_1"] = df["daily_revenue"].shift(1)
    df["lag_7"] = df["daily_revenue"].shift(7)
    df["lag_14"] = df["daily_revenue"].shift(14)
    df["lag_30"] = df["daily_revenue"].shift(30)

    # Rolling features
    # Shift first to prevent data leakage.
    previous_revenue = df["daily_revenue"].shift(1)

    df["rolling_7"] = (
        previous_revenue.rolling(window=7).mean()
    )

    df["rolling_30"] = (
        previous_revenue.rolling(window=30).mean()
    )

    df["rolling_7_std"] = (
        previous_revenue.rolling(window=7).std()
    )

    df["rolling_30_std"] = (
        previous_revenue.rolling(window=30).std()
    )

    return df


# --------------------------------------------------
# DATASET VALIDATION
# --------------------------------------------------

def validate_dataset(df):

    feature_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "day_sin",
        "day_cos",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_30",
        "rolling_7",
        "rolling_30",
        "rolling_7_std",
        "rolling_30_std"
    ]

    print("\nFEATURE DATASET V2 OVERVIEW")
    print("=" * 70)

    print(f"Total rows: {len(df):,}")
    print(f"Total features: {len(feature_columns)}")

    print("\nMISSING VALUES")
    print("-" * 70)

    print(df[feature_columns].isnull().sum())

    print("\nFIRST 5 RECORDS")
    print("-" * 70)

    print(
        df[
            ["date", "daily_revenue"] + feature_columns
        ].head(5).to_string(index=False)
    )

    print("\nLAST 5 RECORDS")
    print("-" * 70)

    print(
        df[
            ["date", "daily_revenue"] + feature_columns
        ].tail(5).to_string(index=False)
    )

    return feature_columns


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    df = prepare_daily_sales()

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    featured_df = create_features_v2(df)

    feature_columns = validate_dataset(featured_df)

    # Remove rows with missing lag/rolling values.
    model_df = featured_df.dropna(
        subset=feature_columns
    ).reset_index(drop=True)

    output_file = (
        FEATURES_DIR / "sales_forecasting_features_v2.csv"
    )

    model_df.to_csv(
        output_file,
        index=False
    )

    print("\nFINAL MODEL DATASET V2")
    print("=" * 70)

    print(
        f"Rows before removing missing values: "
        f"{len(featured_df):,}"
    )

    print(
        f"Rows after removing missing values: "
        f"{len(model_df):,}"
    )

    print(
        f"Rows removed: "
        f"{len(featured_df) - len(model_df):,}"
    )

    print("\nFEATURE DATASET V2 SAVED TO:")
    print(output_file)


if __name__ == "__main__":
    main()
