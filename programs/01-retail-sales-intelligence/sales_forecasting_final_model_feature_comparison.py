from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = PROJECT_ROOT / "programs" / "01-retail-sales-intelligence"
PROGRAM_OUTPUT_DIR = PROGRAM_DIR / "outputs" / "program_06_sales_forecasting"

FEATURES_FILE = (
    PROGRAM_OUTPUT_DIR / "features" / "sales_forecasting_features_v2.csv"
)
EVALUATION_DIR = PROGRAM_OUTPUT_DIR / "evaluation"
PREDICTIONS_DIR = PROGRAM_OUTPUT_DIR / "predictions"

TARGET = "daily_revenue"
TEST_SIZE = 0.20
RANDOM_STATE = 42

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_split": 2,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

FEATURE_SETS = {
    "Random_Forest_3_Features": [
        "lag_7",
        "lag_14",
        "lag_30",
    ],
    "Random_Forest_14_Features": [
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
    ],
}

METRICS_FILE = EVALUATION_DIR / "final_model_feature_comparison.csv"
PREDICTIONS_FILE = PREDICTIONS_DIR / "final_model_feature_comparison_predictions.csv"


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURES_FILE}\n"
            "Run sales_forecasting_features_v2.py first."
        )

    df = pd.read_csv(FEATURES_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    required_columns = {"date", TARGET}
    for columns in FEATURE_SETS.values():
        required_columns.update(columns)

    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df["date"].isna().any() or df["date"].duplicated().any():
        raise ValueError("Dates contain missing or duplicate values.")

    numeric_columns = sorted(required_columns - {"date"})
    if not np.isfinite(df[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Model data contains missing or non-finite values.")

    if (df[TARGET] < 0).any():
        raise ValueError("Target contains negative revenue values.")

    print(f"Loaded dataset: {FEATURES_FILE}")
    return df


# --------------------------------------------------
# 3. METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    absolute_errors = np.abs(actual - predicted)
    actual_total = np.sum(np.abs(actual))

    wape = (
        np.sum(absolute_errors) / actual_total * 100
        if actual_total > 0
        else np.nan
    )

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "WAPE_pct": wape,
        "R2": r2_score(actual, predicted),
        "actual_zero_days": int(np.sum(actual == 0)),
        "test_days": int(len(actual)),
    }


# --------------------------------------------------
# 4. COMMON TEMPORAL HOLDOUT COMPARISON
# --------------------------------------------------

def run_comparison(df):
    split_index = int(len(df) * (1 - TEST_SIZE))

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Insufficient rows for the configured temporal split.")

    print("\nCONTROLLED FINAL-MODEL FEATURE COMPARISON")
    print("=" * 78)
    print(f"Total observations: {len(df):,}")
    print(f"Training observations: {len(train_df):,}")
    print(f"Testing observations: {len(test_df):,}")
    print(
        f"Training period: {train_df['date'].min().date()} "
        f"to {train_df['date'].max().date()}"
    )
    print(
        f"Testing period: {test_df['date'].min().date()} "
        f"to {test_df['date'].max().date()}"
    )
    print("Both models use the same chronological split and fixed parameters.")

    actual = test_df[TARGET].to_numpy(dtype=float)
    prediction_records = []
    metric_records = []

    for model_name, features in FEATURE_SETS.items():
        print(f"\nTraining {model_name} ({len(features)} features)")

        model = RandomForestRegressor(**MODEL_PARAMS)
        model.fit(train_df[features], train_df[TARGET])

        predictions = model.predict(test_df[features])
        metrics = calculate_metrics(actual, predictions)

        metric_records.append({
            "model": model_name,
            "feature_count": len(features),
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_start": train_df["date"].min().date(),
            "train_end": train_df["date"].max().date(),
            "test_start": test_df["date"].min().date(),
            "test_end": test_df["date"].max().date(),
            **metrics,
        })

        for date, actual_value, predicted_value in zip(
            test_df["date"], actual, predictions
        ):
            prediction_records.append({
                "date": date,
                "model": model_name,
                "actual_revenue": actual_value,
                "predicted_revenue": predicted_value,
                "absolute_error": abs(actual_value - predicted_value),
            })

        print(
            f"MAE={metrics['MAE']:,.2f} | "
            f"RMSE={metrics['RMSE']:,.2f} | "
            f"WAPE={metrics['WAPE_pct']:.2f}% | "
            f"R2={metrics['R2']:.4f}"
        )

    metrics_df = pd.DataFrame(metric_records)
    predictions_df = pd.DataFrame(prediction_records)

    metrics_df = metrics_df.sort_values("MAE").reset_index(drop=True)

    if len(metrics_df) == 2:
        baseline_mae = metrics_df.loc[
            metrics_df["model"] == "Random_Forest_3_Features", "MAE"
        ].iloc[0]
        metrics_df["MAE_change_vs_3_features"] = (
            metrics_df["MAE"] - baseline_mae
        )
        metrics_df["MAE_change_pct_vs_3_features"] = (
            metrics_df["MAE_change_vs_3_features"] / baseline_mae * 100
        )

    return metrics_df, predictions_df


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    metrics_df, predictions_df = run_comparison(df)

    metrics_df.to_csv(METRICS_FILE, index=False)
    predictions_df.to_csv(PREDICTIONS_FILE, index=False)

    print("\n" + "=" * 78)
    print("FINAL-MODEL COMPARISON — LOWER MAE / RMSE / WAPE IS BETTER")
    print("=" * 78)
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    print("\nSAVED FILES")
    print(METRICS_FILE)
    print(PREDICTIONS_FILE)

    print("\nIMPORTANT EVALUATION SCOPE")
    print(
        "This is a chronological 80/20 holdout with rolling one-step-ahead "
        "features."
    )
    print(
        "Lag and rolling features for each test date use actual revenue "
        "observed on preceding dates."
    )
    print(
        "This does not measure recursive multi-day forecasting when future "
        "actual revenue is unavailable."
    )
    print("MAPE is intentionally omitted because zero-revenue days exist.")


if __name__ == "__main__":
    main()
