from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = BASE_DIR / "outputs"
PROGRAM_OUTPUT_DIR = OUTPUT_ROOT / "program_06_sales_forecasting"

FEATURES_FILE = (
    PROGRAM_OUTPUT_DIR / "features" / "sales_forecasting_features_v2.csv"
)

EVALUATION_DIR = PROGRAM_OUTPUT_DIR / "evaluation"
FOLD_RESULTS_FILE = EVALUATION_DIR / "model_benchmark_fold_results.csv"
SUMMARY_FILE = EVALUATION_DIR / "model_benchmark_summary.csv"

TARGET = "daily_revenue"
N_SPLITS = 3
TEST_SIZE = 45

RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_split": 2,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}

BASELINE_FEATURES = ["lag_7", "lag_14", "lag_30"]

ALL_FEATURES = [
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
    "rolling_30_std",
]


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset was not found: {FEATURES_FILE}\\n"
            "Run sales_forecasting_features_v2.py first."
        )

    df = pd.read_csv(FEATURES_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    required = set(ALL_FEATURES + [TARGET, "date"])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df["date"].isna().any() or df["date"].duplicated().any():
        raise ValueError("Dates contain missing or duplicate values.")

    numeric = ALL_FEATURES + [TARGET]
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains missing or non-finite model values.")

    print(f"Loaded feature dataset: {FEATURES_FILE}")
    return df


# --------------------------------------------------
# 3. EVALUATION HELPERS
# --------------------------------------------------

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def run_benchmarks(df):
    # Every model is evaluated on exactly the same dates and folds.
    splitter = TimeSeriesSplit(n_splits=N_SPLITS, test_size=TEST_SIZE)
    splits = list(splitter.split(df))

    records = []

    print("\nMODEL BENCHMARK")
    print("=" * 78)
    print(f"Observations: {len(df):,}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Validation: {N_SPLITS} time-series folds, {TEST_SIZE} rows per fold")
    print("Models: Naive Lag-7, Random Forest Baseline, Random Forest All-14")
    print("-" * 78)

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        y_test = test_df[TARGET].to_numpy()

        # Benchmark 1: naive seasonal forecast.
        # Predict each test day's revenue using revenue from seven days earlier.
        naive_predictions = test_df["lag_7"].to_numpy()
        metrics = calculate_metrics(y_test, naive_predictions)
        records.append({
            "model": "Naive_Lag_7",
            "fold": fold,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "test_start": test_df["date"].min().date(),
            "test_end": test_df["date"].max().date(),
            **metrics,
        })
        print(
            f"Fold {fold} | Naive Lag-7 | "
            f"MAE={metrics['MAE']:,.2f} | "
            f"RMSE={metrics['RMSE']:,.2f} | R2={metrics['R2']:.4f}"
        )

        # Benchmark 2 and 3: Random Forest with fixed parameters.
        for model_name, features in [
            ("Random_Forest_Baseline_3_Lags", BASELINE_FEATURES),
            ("Random_Forest_All_14", ALL_FEATURES),
        ]:
            model = RandomForestRegressor(**RF_PARAMS)
            model.fit(train_df[features], train_df[TARGET])
            predictions = model.predict(test_df[features])

            metrics = calculate_metrics(y_test, predictions)
            records.append({
                "model": model_name,
                "fold": fold,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "test_start": test_df["date"].min().date(),
                "test_end": test_df["date"].max().date(),
                **metrics,
            })
            print(
                f"Fold {fold} | {model_name} | "
                f"MAE={metrics['MAE']:,.2f} | "
                f"RMSE={metrics['RMSE']:,.2f} | R2={metrics['R2']:.4f}"
            )

    fold_df = pd.DataFrame(records)

    summary_df = (
        fold_df.groupby("model", as_index=False)
        .agg(
            mean_MAE=("MAE", "mean"),
            std_MAE=("MAE", "std"),
            mean_RMSE=("RMSE", "mean"),
            std_RMSE=("RMSE", "std"),
            mean_R2=("R2", "mean"),
            std_R2=("R2", "std"),
        )
        .sort_values("mean_MAE")
        .reset_index(drop=True)
    )

    naive_mae = summary_df.loc[
        summary_df["model"] == "Naive_Lag_7", "mean_MAE"
    ].iloc[0]
    summary_df["MAE_change_vs_naive"] = summary_df["mean_MAE"] - naive_mae
    summary_df["MAE_change_pct_vs_naive"] = (
        summary_df["MAE_change_vs_naive"] / naive_mae * 100
    )

    return fold_df, summary_df


# --------------------------------------------------
# 4. SAVE RESULTS
# --------------------------------------------------

def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    fold_df, summary_df = run_benchmarks(df)

    fold_df.to_csv(FOLD_RESULTS_FILE, index=False)
    summary_df.to_csv(SUMMARY_FILE, index=False)

    print("\n" + "=" * 78)
    print("BENCHMARK SUMMARY — LOWER MAE IS BETTER")
    print("=" * 78)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    print("\nSaved results:")
    print(FOLD_RESULTS_FILE)
    print(SUMMARY_FILE)

    print("\nNote: These are rolling one-step-ahead fold evaluations.")
    print("They are not an untouched final holdout or recursive multi-day forecast.")


if __name__ == "__main__":
    main()
