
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

sys.path.append(str(PROJECT_ROOT))

OUTPUT_DIR = (
    PROJECT_ROOT
    / "programs/01-retail-sales-intelligence/outputs"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "programs/01-retail-sales-intelligence/models"
)

MODEL_FILE = MODEL_DIR / "sales_anomaly_detector.joblib"

OUTPUT_FILE = OUTPUT_DIR / "daily_sales_anomalies.csv"

SUMMARY_FILE = OUTPUT_DIR / "anomaly_summary.csv"


FEATURES = [
    "daily_revenue",
    "daily_orders",
    "unique_customers",
    "day_sin",
    "day_cos",
]


# --------------------------------------------------
# 2. Load sales data
# --------------------------------------------------

from shared.load_sales_data import load_sales_data


def load_data():

    df = load_sales_data()

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    return df


# --------------------------------------------------
# 3. Prepare daily sales
# --------------------------------------------------

def prepare_daily_sales(df):

    df = df.copy()

    # Normalize dates to remove time components
    df["order_date"] = (
        pd.to_datetime(df["order_date"]).dt.normalize()
    )

    daily_sales = (
        df.groupby("order_date")
        .agg(
            daily_revenue=("estimated_sales", "sum"),
            daily_orders=("order_id", "count"),
            unique_customers=("customer_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"order_date": "date"})
    )

    daily_sales = (
        daily_sales.sort_values("date")
        .reset_index(drop=True)
    )

    # Create continuous daily date range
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

    # Fill missing values
    daily_sales["daily_revenue"] = (
        daily_sales["daily_revenue"]
        .fillna(0)
        .astype(float)
    )

    count_columns = [
        "daily_orders",
        "unique_customers",
    ]

    daily_sales[count_columns] = (
        daily_sales[count_columns]
        .fillna(0)
        .astype(int)
    )

    # Cyclical encoding of day of week
    day_of_week = daily_sales["date"].dt.day_of_week

    daily_sales["day_sin"] = np.sin(
        2 * np.pi * day_of_week / 7
    )

    daily_sales["day_cos"] = np.cos(
        2 * np.pi * day_of_week / 7
    )

    return daily_sales


# --------------------------------------------------
# 4. Train Isolation Forest
# --------------------------------------------------

def train_anomaly_model(daily_sales):

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(daily_sales[FEATURES])

    return model


# --------------------------------------------------
# 5. Detect anomalies
# --------------------------------------------------

def detect_anomalies(model, daily_sales):

    results = daily_sales.copy()

    results["anomaly_label"] = model.predict(
        results[FEATURES]
    )

    results["anomaly_score"] = model.decision_function(
        results[FEATURES]
    )

    results["is_anomaly"] = (
        results["anomaly_label"] == -1
    )

    return results


# --------------------------------------------------
# 6. Generate anomaly summary
# --------------------------------------------------

def generate_summary(results):

    total_days = len(results)

    anomaly_days = int(
        results["is_anomaly"].sum()
    )

    summary = pd.DataFrame([{
        "total_days": total_days,
        "anomaly_days": anomaly_days,
        "normal_days": total_days - anomaly_days,
        "anomaly_percentage": (
            anomaly_days / total_days * 100
        ),
        "average_daily_revenue": (
            results["daily_revenue"].mean()
        ),
        "average_anomaly_revenue": (
            results.loc[
                results["is_anomaly"],
                "daily_revenue"
            ].mean()
        ),
    }])

    return summary


# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

def save_outputs(model, results, summary):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_FILE,
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )


# --------------------------------------------------
# 8. Main
# --------------------------------------------------

def main():

    df = load_data()

    daily_sales = prepare_daily_sales(df)

    model = train_anomaly_model(daily_sales)

    results = detect_anomalies(
        model,
        daily_sales,
    )

    summary = generate_summary(results)

    save_outputs(
        model,
        results,
        summary,
    )

    print("\nSales Anomaly Detection completed.")

    print("\nDataset shape:", daily_sales.shape)

    print("\nFeatures used:")
    print(FEATURES)

    print("\nAnomaly Summary:")
    print(summary.to_string(index=False))

    print("\nDetected Anomalies:")

    print(
        results.loc[
            results["is_anomaly"],
            [
                "date",
                "daily_revenue",
                "daily_orders",
                "unique_customers",
                "anomaly_score",
            ],
        ].to_string(index=False)
    )

    print("\nModel saved to:", MODEL_FILE)


if __name__ == "__main__":
    main()
