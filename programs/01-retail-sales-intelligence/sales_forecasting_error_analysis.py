from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = PROJECT_ROOT / "programs" / "01-retail-sales-intelligence"
PROGRAM_OUTPUT_DIR = (
    PROGRAM_DIR / "outputs" / "program_06_sales_forecasting"
)

PREDICTIONS_FILE = (
    PROGRAM_OUTPUT_DIR
    / "predictions"
    / "final_model_feature_comparison_predictions.csv"
)

EVALUATION_DIR = PROGRAM_OUTPUT_DIR / "evaluation"
CHARTS_DIR = PROGRAM_OUTPUT_DIR / "charts"

SEGMENT_METRICS_FILE = EVALUATION_DIR / "error_analysis_by_sales_segment.csv"
WORST_ERRORS_FILE = EVALUATION_DIR / "top_20_largest_prediction_errors.csv"

ACTUAL_PREDICTED_CHART = CHARTS_DIR / "actual_vs_predicted_revenue.png"
ERROR_OVER_TIME_CHART = CHARTS_DIR / "absolute_prediction_error_over_time.png"


# --------------------------------------------------
# 2. LOAD AND VALIDATE
# --------------------------------------------------

def load_predictions():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTIONS_FILE}\n"
            "Run sales_forecasting_final_model_feature_comparison.py first."
        )

    df = pd.read_csv(PREDICTIONS_FILE, parse_dates=["date"])

    required = {
        "date",
        "model",
        "actual_revenue",
        "predicted_revenue",
        "absolute_error",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df[list(required - {"date", "model"})].isna().any().any():
        raise ValueError("Prediction file contains missing numeric values.")

    if df.duplicated(["date", "model"]).any():
        raise ValueError("Duplicate date/model records found.")

    if not np.isfinite(
        df[["actual_revenue", "predicted_revenue", "absolute_error"]]
        .to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite values found in prediction data.")

    # Confirm that both models were evaluated on the same actual observations.
    actual_counts = df.groupby("date")["actual_revenue"].nunique()
    if (actual_counts > 1).any():
        raise ValueError("Actual revenue differs between models for the same date.")

    df["sales_segment"] = np.where(
        df["actual_revenue"] == 0,
        "Zero-sales days",
        "Days with sales",
    )

    return df.sort_values(["model", "date"]).reset_index(drop=True)


# --------------------------------------------------
# 3. SEGMENT-LEVEL ERROR METRICS
# --------------------------------------------------

def calculate_segment_metrics(df):
    records = []

    for (model, segment), group in df.groupby(["model", "sales_segment"]):
        actual = group["actual_revenue"].to_numpy(dtype=float)
        predicted = group["predicted_revenue"].to_numpy(dtype=float)
        absolute_error = np.abs(actual - predicted)

        actual_total = np.sum(np.abs(actual))
        wape = (
            np.sum(absolute_error) / actual_total * 100
            if actual_total > 0
            else np.nan
        )

        records.append({
            "model": model,
            "sales_segment": segment,
            "days": len(group),
            "mean_actual_revenue": np.mean(actual),
            "mean_predicted_revenue": np.mean(predicted),
            "MAE": np.mean(absolute_error),
            "RMSE": np.sqrt(np.mean((actual - predicted) ** 2)),
            "WAPE_pct": wape,
            "mean_absolute_error": np.mean(absolute_error),
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# 4. WORST PREDICTION ERRORS
# --------------------------------------------------

def find_worst_errors(df, top_n=20):
    frames = []

    for model, group in df.groupby("model"):
        worst = group.nlargest(top_n, "absolute_error").copy()
        worst["error_rank_within_model"] = range(1, len(worst) + 1)
        frames.append(worst)

    result = pd.concat(frames, ignore_index=True)
    return result[
        [
            "model",
            "error_rank_within_model",
            "date",
            "actual_revenue",
            "predicted_revenue",
            "absolute_error",
            "sales_segment",
        ]
    ]


# --------------------------------------------------
# 5. CHARTS
# --------------------------------------------------

def create_actual_vs_predicted_chart(df):
    actual = (
        df[["date", "actual_revenue"]]
        .drop_duplicates("date")
        .sort_values("date")
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(
        actual["date"],
        actual["actual_revenue"],
        label="Actual revenue",
        linewidth=2,
    )

    for model, group in df.groupby("model"):
        group = group.sort_values("date")
        ax.plot(
            group["date"],
            group["predicted_revenue"],
            label=model.replace("_", " "),
            alpha=0.85,
        )

    ax.set_title("Actual vs Predicted Daily Revenue")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(ACTUAL_PREDICTED_CHART, dpi=150)
    plt.close(fig)


def create_error_over_time_chart(df):
    fig, ax = plt.subplots(figsize=(14, 6))

    for model, group in df.groupby("model"):
        group = group.sort_values("date")
        ax.plot(
            group["date"],
            group["absolute_error"],
            label=model.replace("_", " "),
            alpha=0.85,
        )

    ax.set_title("Absolute Prediction Error Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Absolute error")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(ERROR_OVER_TIME_CHART, dpi=150)
    plt.close(fig)


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_predictions()

    segment_metrics = calculate_segment_metrics(df)
    worst_errors = find_worst_errors(df)

    segment_metrics.to_csv(SEGMENT_METRICS_FILE, index=False)
    worst_errors.to_csv(WORST_ERRORS_FILE, index=False)

    create_actual_vs_predicted_chart(df)
    create_error_over_time_chart(df)

    print("\nERROR ANALYSIS")
    print("=" * 78)
    print(f"Models: {df['model'].nunique()}")
    print(f"Dates: {df['date'].nunique()}")
    print(
        f"Test period: {df['date'].min().date()} "
        f"to {df['date'].max().date()}"
    )
    print(
        f"Actual zero-sales days: "
        f"{df.loc[df['model'] == df['model'].iloc[0], 'actual_revenue'].eq(0).sum()}"
    )

    print("\nERROR METRICS BY SALES SEGMENT")
    print("-" * 78)
    print(
        segment_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:,.2f}",
        )
    )

    print("\nTOP 10 LARGEST ERRORS — EACH MODEL")
    print("-" * 78)
    for model, group in worst_errors.groupby("model"):
        print(f"\n{model}")
        print(
            group.head(10).to_string(
                index=False,
                float_format=lambda value: f"{value:,.2f}",
            )
        )

    print("\nSAVED FILES")
    print(SEGMENT_METRICS_FILE)
    print(WORST_ERRORS_FILE)
    print(ACTUAL_PREDICTED_CHART)
    print(ERROR_OVER_TIME_CHART)

    print(
        "\nInterpretation note: WAPE is undefined for the zero-sales segment "
        "because its actual-revenue denominator is zero. MAE and RMSE are "
        "reported for that segment instead."
    )


if __name__ == "__main__":
    main()
