from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = PROJECT_ROOT / "programs" / "01-retail-sales-intelligence"
PROGRAM_OUTPUT_DIR = (
    PROGRAM_DIR / "outputs" / "program_06_sales_forecasting"
)

WEEKLY_DATA_FILE = (
    PROGRAM_OUTPUT_DIR / "eda" / "weekly_sales_dataset.csv"
)
EVALUATION_DIR = PROGRAM_OUTPUT_DIR / "evaluation"

METRICS_FILE = EVALUATION_DIR / "weekly_baseline_benchmark.csv"
PREDICTIONS_FILE = (
    PROGRAM_OUTPUT_DIR
    / "predictions"
    / "weekly_baseline_predictions.csv"
)

TARGET = "weekly_revenue"
TEST_SIZE = 0.20
SEASONAL_LAG = 4
ROLLING_WINDOW = 4


# --------------------------------------------------
# 2. LOAD COMPLETE WEEKS
# --------------------------------------------------

def load_weekly_data():
    if not WEEKLY_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Weekly dataset not found: {WEEKLY_DATA_FILE}\n"
            "Run sales_forecasting_weekly_eda.py first."
        )

    df = pd.read_csv(
        WEEKLY_DATA_FILE,
        parse_dates=["week_start_saturday", "week_ending_friday"],
    )

    required = {
        "week_start_saturday",
        "week_ending_friday",
        "days_observed",
        "is_complete_week",
        TARGET,
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.loc[df["is_complete_week"].astype(bool)].copy()
    df = df.sort_values("week_ending_friday").reset_index(drop=True)

    if df.empty:
        raise ValueError("No complete weeks available.")

    if df["week_ending_friday"].isna().any():
        raise ValueError("Missing week-ending dates.")

    if df["week_ending_friday"].duplicated().any():
        raise ValueError("Duplicate weekly periods found.")

    if not np.isfinite(df[TARGET].to_numpy(dtype=float)).all():
        raise ValueError("Weekly revenue contains missing or non-finite values.")

    if (df[TARGET] < 0).any():
        raise ValueError("Negative weekly revenue found.")

    if (df["days_observed"] != 7).any():
        raise ValueError("Incomplete week remained after filtering.")

    return df


# --------------------------------------------------
# 3. BASELINE FORECASTS
# --------------------------------------------------

def run_benchmark(df):
    split_index = int(len(df) * (1 - TEST_SIZE))
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    if len(train_df) <= max(SEASONAL_LAG, ROLLING_WINDOW):
        raise ValueError("Not enough training weeks for baseline forecasts.")

    all_values = df[TARGET].to_numpy(dtype=float)
    train_values = train_df[TARGET].to_numpy(dtype=float)

    predictions = {
        "Naive_Last_Week": [],
        "Seasonal_Naive_4_Weeks": [],
        "Rolling_Mean_4_Weeks": [],
        "Expanding_Mean": [],
    }

    actual_values = []
    records = []

    for test_position in range(len(test_df)):
        global_position = split_index + test_position
        actual = all_values[global_position]
        history = all_values[:global_position]

        forecast_values = {
            "Naive_Last_Week": history[-1],
            "Seasonal_Naive_4_Weeks": history[-SEASONAL_LAG],
            "Rolling_Mean_4_Weeks": np.mean(history[-ROLLING_WINDOW:]),
            "Expanding_Mean": np.mean(train_values),
        }

        date = test_df.iloc[test_position]["week_ending_friday"]
        actual_values.append(actual)

        for model_name, prediction in forecast_values.items():
            predictions[model_name].append(float(prediction))
            records.append({
                "week_ending_friday": date,
                "model": model_name,
                "actual_weekly_revenue": actual,
                "predicted_weekly_revenue": float(prediction),
                "absolute_error": abs(actual - prediction),
            })

    actual_array = np.asarray(actual_values, dtype=float)
    metric_records = []

    for model_name, predicted_values in predictions.items():
        predicted_array = np.asarray(predicted_values, dtype=float)
        absolute_error = np.abs(actual_array - predicted_array)
        actual_total = np.sum(np.abs(actual_array))

        metric_records.append({
            "model": model_name,
            "train_weeks": len(train_df),
            "test_weeks": len(test_df),
            "test_start": test_df["week_ending_friday"].min().date(),
            "test_end": test_df["week_ending_friday"].max().date(),
            "MAE": mean_absolute_error(actual_array, predicted_array),
            "RMSE": np.sqrt(mean_squared_error(actual_array, predicted_array)),
            "WAPE_pct": (
                np.sum(absolute_error) / actual_total * 100
                if actual_total > 0
                else np.nan
            ),
            "R2": r2_score(actual_array, predicted_array),
        })

    metrics_df = (
        pd.DataFrame(metric_records)
        .sort_values("MAE")
        .reset_index(drop=True)
    )
    predictions_df = pd.DataFrame(records)

    return train_df, test_df, metrics_df, predictions_df


# --------------------------------------------------
# 4. MAIN
# --------------------------------------------------

def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)

    df = load_weekly_data()
    train_df, test_df, metrics_df, predictions_df = run_benchmark(df)

    metrics_df.to_csv(METRICS_FILE, index=False)
    predictions_df.to_csv(PREDICTIONS_FILE, index=False)

    print("\nWEEKLY BASELINE FORECAST BENCHMARK")
    print("=" * 78)
    print(f"Complete weeks: {len(df)}")
    print(f"Training weeks: {len(train_df)}")
    print(f"Testing weeks: {len(test_df)}")
    print(
        f"Training period: {train_df['week_ending_friday'].min().date()} "
        f"to {train_df['week_ending_friday'].max().date()}"
    )
    print(
        f"Testing period: {test_df['week_ending_friday'].min().date()} "
        f"to {test_df['week_ending_friday'].max().date()}"
    )

    print("\nBASELINE RESULTS — LOWER MAE / RMSE / WAPE IS BETTER")
    print("-" * 78)
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    print("\nSAVED FILES")
    print(METRICS_FILE)
    print(PREDICTIONS_FILE)

    print("\nEvaluation is rolling one-step-ahead.")
    print(
        "For each test week, prior observed weekly revenue is available. "
        "This is not a recursive multi-week forecast."
    )
    print(
        "The first and last partial weeks are excluded; only complete "
        "Saturday-Friday weeks are evaluated."
    )


if __name__ == "__main__":
    main()
