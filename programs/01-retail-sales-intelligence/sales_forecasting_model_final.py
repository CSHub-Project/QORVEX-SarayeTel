
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
)


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROGRAM_DIR = PROJECT_ROOT / "programs/01-retail-sales-intelligence"
OUTPUT_ROOT = PROGRAM_DIR / "outputs"
PROGRAM_OUTPUT_DIR = OUTPUT_ROOT / "program_06_sales_forecasting"

FEATURES_FILE = (
    PROGRAM_OUTPUT_DIR / "features" / "sales_forecasting_features_v2.csv"
)
EVALUATION_DIR = PROGRAM_OUTPUT_DIR / "evaluation"
PREDICTIONS_DIR = PROGRAM_OUTPUT_DIR / "predictions"

# Keep trained model artifacts in the existing models directory.
MODEL_DIR = PROGRAM_DIR / "models"
MODEL_FILE = MODEL_DIR / "sales_forecasting_rf_final.joblib"

FEATURES = ["lag_7", "lag_14", "lag_30"]
TARGET = "daily_revenue"

TEST_SIZE = 0.20


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

def load_feature_data():
    df = pd.read_csv(FEATURES_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    return df


# --------------------------------------------------
# 3. Temporal train-test split
# --------------------------------------------------

def split_data(df):
    split_index = int(len(df) * (1 - TEST_SIZE))

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    return X_train, X_test, y_train, y_test, test_df


# --------------------------------------------------
# 4. Train final model
# --------------------------------------------------

def train_model(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=2,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    return model


# --------------------------------------------------
# 5. Evaluate model
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    metrics = {
        "Model": "Random Forest - Final",
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "MAPE": mean_absolute_percentage_error(y_test, predictions) * 100,
        "R2": r2_score(y_test, predictions),
    }

    return metrics, predictions


# --------------------------------------------------
# 6. Save outputs
# --------------------------------------------------

def save_results(model, metrics, test_df, predictions):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(
        EVALUATION_DIR / "sales_forecasting_final_metrics.csv",
        index=False,
    )

    predictions_df = pd.DataFrame({
        "date": test_df["date"].values,
        "actual_revenue": test_df[TARGET].values,
        "predicted_revenue": predictions,
        "absolute_error": np.abs(
            test_df[TARGET].values - predictions
        ),
    })

    predictions_df.to_csv(
        PREDICTIONS_DIR / "sales_forecasting_final_predictions.csv",
        index=False,
    )

    return predictions_df


# --------------------------------------------------
# 7. Main
# --------------------------------------------------

def main():
    df = load_feature_data()

    X_train, X_test, y_train, y_test, test_df = split_data(df)

    model = train_model(X_train, y_train)

    metrics, predictions = evaluate_model(model, X_test, y_test)

    save_results(model, metrics, test_df, predictions)

    print("\nTraining completed successfully.")

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    print("\nTest period:")
    print(test_df["date"].min(), "to", test_df["date"].max())

    print("\nFinal Model Metrics:")

    for name, value in metrics.items():
        if isinstance(value, (int, float, np.number)):
            print(f"{name}: {value:,.4f}")
        else:
            print(f"{name}: {value}")

    print(f"\nModel saved to: {MODEL_FILE}")


if __name__ == "__main__":
    main()
