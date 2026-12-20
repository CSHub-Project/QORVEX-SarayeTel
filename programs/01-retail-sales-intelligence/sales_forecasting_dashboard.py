
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "programs/01-retail-sales-intelligence/outputs"
)

METRICS_FILE = OUTPUT_DIR / "sales_forecasting_final_metrics.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "sales_forecasting_final_predictions.csv"


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

@st.cache_data
def load_data():
    metrics = pd.read_csv(METRICS_FILE)

    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        parse_dates=["date"],
    )

    predictions = predictions.sort_values("date")

    return metrics, predictions


metrics_df, predictions_df = load_data()

metrics = metrics_df.iloc[0]


# --------------------------------------------------
# 3. Dashboard title
# --------------------------------------------------

st.title("📈 Sales Forecasting Dashboard")

st.caption(
    "Daily revenue forecasting using a Random Forest regression model"
)

st.info(
    "This dashboard uses synthetic demonstration data. "
    "It does not represent actual SarayeTel operational records."
)


# --------------------------------------------------
# 4. Sidebar filters
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

min_date = predictions_df["date"].min().date()
max_date = predictions_df["date"].max().date()

date_range = st.sidebar.date_input(
    "Order Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

filtered_df = predictions_df[
    (predictions_df["date"].dt.date >= start_date)
    & (predictions_df["date"].dt.date <= end_date)
].copy()


# --------------------------------------------------
# 5. KPI metrics
# --------------------------------------------------

st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "MAE",
    f"{metrics['MAE'] / 1e9:.3f} B",
)

col2.metric(
    "RMSE",
    f"{metrics['RMSE'] / 1e9:.3f} B",
)

col3.metric(
    "MAPE",
    f"{metrics['MAPE']:.2f}%",
)

col4.metric(
    "R²",
    f"{metrics['R2']:.4f}",
)

st.divider()


# --------------------------------------------------
# 6. Filtered prediction metrics
# --------------------------------------------------

st.subheader("Forecast Analysis")

if filtered_df.empty:
    st.warning("No data available for the selected date range.")

else:
    actual = filtered_df["actual_revenue"]
    predicted = filtered_df["predicted_revenue"]

    mae = (actual - predicted).abs().mean()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Period MAE",
        f"{mae / 1e9:.3f} B",
    )

    col2.metric(
        "Actual Revenue",
        f"{actual.sum() / 1e9:.2f} B",
    )

    col3.metric(
        "Predicted Revenue",
        f"{predicted.sum() / 1e9:.2f} B",
    )

    # --------------------------------------------------
    # 7. Actual vs predicted revenue
    # --------------------------------------------------

    comparison_df = filtered_df.melt(
        id_vars="date",
        value_vars=[
            "actual_revenue",
            "predicted_revenue",
        ],
        var_name="Series",
        value_name="Revenue",
    )

    comparison_df["Series"] = comparison_df["Series"].replace({
        "actual_revenue": "Actual Revenue",
        "predicted_revenue": "Predicted Revenue",
    })

    fig_comparison = px.line(
        comparison_df,
        x="date",
        y="Revenue",
        color="Series",
        title="Actual vs Predicted Daily Revenue",
        labels={
            "date": "Date",
            "Revenue": "Revenue",
            "Series": "Series",
        },
    )

    st.plotly_chart(
        fig_comparison,
        use_container_width=True,
    )

    # --------------------------------------------------
    # 8. Forecast errors
    # --------------------------------------------------

    fig_error = px.bar(
        filtered_df,
        x="date",
        y="absolute_error",
        title="Daily Absolute Forecast Error",
        labels={
            "date": "Date",
            "absolute_error": "Absolute Error",
        },
    )

    st.plotly_chart(
        fig_error,
        use_container_width=True,
    )

    # --------------------------------------------------
    # 9. Prediction table
    # --------------------------------------------------

    st.subheader("Prediction Details")

    display_df = filtered_df.copy()

    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------
    # 10. Download filtered predictions
    # --------------------------------------------------

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Predictions CSV",
        data=csv_data,
        file_name="sales_forecasting_predictions.csv",
        mime="text/csv",
    )


# --------------------------------------------------
# 11. Model information
# --------------------------------------------------

with st.expander("Model Information and Limitations"):

    st.write("**Model:** Random Forest Regressor")

    st.write("**Selected features:** lag_7, lag_14, lag_30")

    st.write(
        "**Hyperparameters:** "
        "n_estimators=300, max_depth=8, "
        "min_samples_split=2, min_samples_leaf=2"
    )

    st.write(
        "**Evaluation:** Temporal 80/20 train-test split "
        "with rolling one-step-ahead predictions."
    )

    st.warning(
        "The evaluation data were also used during earlier "
        "model-selection experiments. Therefore, this is not "
        "an untouched holdout evaluation. The model has not "
        "been validated for recursive 30-day forecasting."
    )
