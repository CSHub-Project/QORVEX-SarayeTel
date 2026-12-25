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
OUTPUT_DIR = BASE_DIR / "outputs"

# The feature dataset remains in its current location for now.
FEATURES_FILE = (
    OUTPUT_DIR
    / "program_06_sales_forecasting"
    / "features"
    / "sales_forecasting_features_v2.csv"
)

# Experiment results are stored in the Program 06 evaluation folder.
EVALUATION_DIR = OUTPUT_DIR / "program_06_sales_forecasting" / "evaluation"
FOLD_RESULTS_FILE = EVALUATION_DIR / "feature_comparison_fold_results.csv"
SUMMARY_FILE = EVALUATION_DIR / "feature_comparison_summary.csv"

TARGET = "daily_revenue"
N_SPLITS = 3
TEST_SIZE = 45

# Keep the current final-model parameters fixed so this experiment
# isolates the effect of feature selection.
MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_split": 2,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}

FEATURE_SETS = {
    "Baseline_Lags": ["lag_7", "lag_14", "lag_30"],
    "Calendar_and_Cyclical": [
        "lag_7", "lag_14", "lag_30",
        "day_of_week", "day_of_month", "month", "is_weekend",
        "day_sin", "day_cos",
    ],
    "Rolling_Mean": [
        "lag_7", "lag_14", "lag_30", "rolling_7", "rolling_30",
    ],
    "Rolling_Std": [
        "lag_7", "lag_14", "lag_30",
        "rolling_7_std", "rolling_30_std",
    ],
    "All_14_Features": [
        "day_of_week", "day_of_month", "month", "is_weekend",
        "day_sin", "day_cos", "lag_1", "lag_7", "lag_14", "lag_30",
        "rolling_7", "rolling_30", "rolling_7_std", "rolling_30_std",
    ],
}


def load_data():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURES_FILE}\n"
            "Run sales_forecasting_features_v2.py first."
        )

    df = pd.read_csv(FEATURES_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    required = {"date", TARGET}
    for features in FEATURE_SETS.values():
        required.update(features)

    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates found in feature dataset.")
    if df["date"].isna().any():
        raise ValueError("Missing dates found in feature dataset.")

    numeric_columns = sorted(required - {"date"})
    if not np.isfinite(df[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in model data.")

    return df


def run_comparison(df):
    # A common complete-case dataset ensures every feature set is tested
    # on exactly the same dates, including the same initial lag warm-up.
    all_features = sorted({f for features in FEATURE_SETS.values() for f in features})
    common_df = df.dropna(subset=all_features + [TARGET]).reset_index(drop=True)

    if len(common_df) <= N_SPLITS * TEST_SIZE:
        raise ValueError("Not enough observations for the configured TimeSeriesSplit.")

    splitter = TimeSeriesSplit(n_splits=N_SPLITS, test_size=TEST_SIZE)
    splits = list(splitter.split(common_df))
    fold_records = []

    print("\nCONTROLLED FEATURE COMPARISON")
    print("=" * 75)
    print(f"Common observations: {len(common_df):,}")
    print(f"Date range: {common_df['date'].min().date()} to {common_df['date'].max().date()}")
    print(f"Validation: {N_SPLITS} time-series folds; {TEST_SIZE} test rows per fold")
    print("Model: RandomForestRegressor with fixed current final-model parameters")

    for set_name, features in FEATURE_SETS.items():
        print(f"\nRunning {set_name} ({len(features)} features)")
        for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
            train_df = common_df.iloc[train_idx]
            test_df = common_df.iloc[test_idx]

            model = RandomForestRegressor(**MODEL_PARAMS)
            model.fit(train_df[features], train_df[TARGET])
            predictions = model.predict(test_df[features])

            mae = mean_absolute_error(test_df[TARGET], predictions)
            rmse = np.sqrt(mean_squared_error(test_df[TARGET], predictions))
            r2 = r2_score(test_df[TARGET], predictions)

            fold_records.append({
                "feature_set": set_name,
                "feature_count": len(features),
                "fold": fold_number,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "train_start": train_df["date"].min().date(),
                "train_end": train_df["date"].max().date(),
                "test_start": test_df["date"].min().date(),
                "test_end": test_df["date"].max().date(),
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            })
            print(f"  Fold {fold_number}: MAE={mae:,.2f} | RMSE={rmse:,.2f} | R2={r2:.4f}")

    fold_df = pd.DataFrame(fold_records)
    summary_df = (
        fold_df.groupby(["feature_set", "feature_count"], as_index=False)
        .agg(
            mean_MAE=("MAE", "mean"),
            std_MAE=("MAE", "std"),
            mean_RMSE=("RMSE", "mean"),
            std_RMSE=("RMSE", "std"),
            mean_R2=("R2", "mean"),
            std_R2=("R2", "std"),
        )
    )

    baseline_mae = summary_df.loc[
        summary_df["feature_set"] == "Baseline_Lags", "mean_MAE"
    ].iloc[0]
    summary_df["MAE_change_vs_baseline"] = summary_df["mean_MAE"] - baseline_mae
    summary_df["MAE_change_pct_vs_baseline"] = (
        summary_df["MAE_change_vs_baseline"] / baseline_mae * 100
    )
    summary_df = summary_df.sort_values("mean_MAE").reset_index(drop=True)
    return fold_df, summary_df


def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    fold_df, summary_df = run_comparison(df)

    fold_df.to_csv(FOLD_RESULTS_FILE, index=False)
    summary_df.to_csv(SUMMARY_FILE, index=False)

    print("\n" + "=" * 75)
    print("FEATURE COMPARISON SUMMARY — LOWER MAE IS BETTER")
    print("=" * 75)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print("\nRESULT FILES")
    print(FOLD_RESULTS_FILE)
    print(SUMMARY_FILE)
    print("\nNegative MAE change = improvement over baseline; positive = worse.")
    print("Review fold-level results too; this is not an untouched final holdout evaluation.")


if __name__ == "__main__":
    main()
