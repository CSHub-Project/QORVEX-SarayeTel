from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


PROGRAM_OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "outputs"
    / "program_07_sales_anomaly_detection"
)
EVALUATION_DIR = PROGRAM_OUTPUT_DIR / "evaluation"

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILE = MODEL_DIR / "sales_anomaly_detector.joblib"

OUTPUT_FILE = EVALUATION_DIR / "daily_sales_anomalies.csv"
SUMMARY_FILE = EVALUATION_DIR / "anomaly_summary.csv"

FEATURES = [
    "daily_revenue",
    "daily_orders",
    "unique_customers",
    "day_sin",
    "day_cos",
]

ORDER_STATUSES = ["fulfilled"]
CONTAMINATION = 0.05
RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load sales data
# --------------------------------------------------

def load_data():
    """Load fulfilled order-item rows from the shared data layer."""

    df = load_sales_data(order_statuses=ORDER_STATUSES)

    required_columns = [
        "order_id",
        "order_date",
        "estimated_sales",
        "customer_id",
    ]
    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns from shared loader: {missing}")

    if df.empty:
        raise ValueError(
            "No fulfilled sales records were returned by load_sales_data()."
        )

    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["estimated_sales"] = pd.to_numeric(
        df["estimated_sales"], errors="coerce"
    )
    df = df.dropna(subset=["order_date", "estimated_sales"])

    if df.empty:
        raise ValueError("No valid dated sales records remain after cleaning.")

    return df


# --------------------------------------------------
# 3. Prepare daily sales
# --------------------------------------------------

def prepare_daily_sales(df):
    """Aggregate order-item rows to one record per calendar day."""

    required_columns = [
        "order_id",
        "order_date",
        "estimated_sales",
        "customer_id",
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("Cannot prepare daily sales from an empty DataFrame.")

    data = df.copy()
    data["order_date"] = pd.to_datetime(
        data["order_date"], errors="coerce"
    ).dt.normalize()
    data["estimated_sales"] = pd.to_numeric(
        data["estimated_sales"], errors="coerce"
    )
    data = data.dropna(subset=["order_date", "estimated_sales"])

    if data.empty:
        raise ValueError("No valid rows available for daily aggregation.")

    daily_sales = (
        data.groupby("order_date")
        .agg(
            daily_revenue=("estimated_sales", "sum"),
            # Count unique orders, not order-item rows.
            daily_orders=("order_id", "nunique"),
            unique_customers=("customer_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"order_date": "date"})
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Fill calendar gaps with zero activity between first and last observed dates.
    full_dates = pd.date_range(
        start=daily_sales["date"].min(),
        end=daily_sales["date"].max(),
        freq="D",
    )

    daily_sales = (
        daily_sales.set_index("date")
        .reindex(full_dates)
        .rename_axis("date")
        .reset_index()
    )

    daily_sales["daily_revenue"] = (
        daily_sales["daily_revenue"].fillna(0).astype(float)
    )
    daily_sales[["daily_orders", "unique_customers"]] = (
        daily_sales[["daily_orders", "unique_customers"]]
        .fillna(0)
        .astype(int)
    )

    day_of_week = daily_sales["date"].dt.dayofweek
    daily_sales["day_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    daily_sales["day_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    if daily_sales[FEATURES].isna().any().any():
        raise ValueError("Missing values found in model features.")

    if not np.isfinite(daily_sales[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in model features.")

    if len(daily_sales) < 20:
        raise ValueError(
            "At least 20 daily observations are required for this MVP model."
        )

    return daily_sales


# --------------------------------------------------
# 4. Train Isolation Forest
# --------------------------------------------------

def train_anomaly_model(daily_sales):
    if daily_sales.empty:
        raise ValueError("Cannot train the model on an empty dataset.")

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(daily_sales[FEATURES])
    return model


# --------------------------------------------------
# 5. Detect anomalies
# --------------------------------------------------

def detect_anomalies(model, daily_sales):
    results = daily_sales.copy()

    results["anomaly_label"] = model.predict(results[FEATURES])
    results["anomaly_score"] = model.decision_function(results[FEATURES])
    results["is_anomaly"] = results["anomaly_label"].eq(-1)

    return results


# --------------------------------------------------
# 6. Generate summary
# --------------------------------------------------

def generate_summary(results):
    if results.empty:
        raise ValueError("Cannot summarize an empty anomaly result.")

    anomaly_mask = results["is_anomaly"]
    anomaly_revenue = results.loc[anomaly_mask, "daily_revenue"]

    summary = pd.DataFrame([{
        "order_statuses": ", ".join(ORDER_STATUSES),
        "total_days": len(results),
        "anomaly_days": int(anomaly_mask.sum()),
        "normal_days": int((~anomaly_mask).sum()),
        "anomaly_percentage": float(anomaly_mask.mean() * 100),
        "average_daily_revenue": float(results["daily_revenue"].mean()),
        "average_anomaly_revenue": (
            float(anomaly_revenue.mean()) if not anomaly_revenue.empty else np.nan
        ),
        "contamination_setting": CONTAMINATION,
    }])

    return summary


# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

def save_outputs(model, results, summary):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)
    results.to_csv(OUTPUT_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)


# --------------------------------------------------
# 8. Main
# --------------------------------------------------

def main():
    sales_data = load_data()
    daily_sales = prepare_daily_sales(sales_data)

    model = train_anomaly_model(daily_sales)
    results = detect_anomalies(model, daily_sales)
    summary = generate_summary(results)

    save_outputs(model, results, summary)

    anomalies = results.loc[
        results["is_anomaly"],
        [
            "date",
            "daily_revenue",
            "daily_orders",
            "unique_customers",
            "anomaly_score",
        ],
    ].sort_values("anomaly_score")

    print("\nSales Anomaly Detection completed.")
    print("=" * 65)
    print(f"Source order statuses: {', '.join(ORDER_STATUSES)}")
    print(f"Order-item rows loaded: {len(sales_data):,}")
    print(f"Daily observations: {len(daily_sales):,}")
    print(
        f"Date range: {daily_sales['date'].min().date()} "
        f"to {daily_sales['date'].max().date()}"
    )

    print("\nFeatures used:")
    print(FEATURES)

    print("\nAnomaly summary:")
    print(summary.to_string(index=False))

    print("\nDetected anomalies:")
    if anomalies.empty:
        print("No anomalies detected.")
    else:
        print(anomalies.to_string(index=False))

    print("\nSaved files:")
    print("Model:", MODEL_FILE)
    print("Anomalies:", OUTPUT_FILE)
    print("Summary:", SUMMARY_FILE)

    print(
        "\nNote: Isolation Forest flags statistically unusual days. "
        "An anomaly is not automatically a business error."
    )


if __name__ == "__main__":
    main()
