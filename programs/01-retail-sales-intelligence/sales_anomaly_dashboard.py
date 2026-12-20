
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "programs/01-retail-sales-intelligence/outputs"
)

ANOMALIES_FILE = OUTPUT_DIR / "daily_sales_anomalies.csv"
SUMMARY_FILE = OUTPUT_DIR / "anomaly_summary.csv"


# --------------------------------------------------
# 2. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Sales Anomaly Detection",
    page_icon="🔎",
    layout="wide",
)

st.title("Sales Anomaly Detection Dashboard")

st.caption(
    "Daily sales anomaly monitoring using Isolation Forest"
)


# --------------------------------------------------
# 3. Load data
# --------------------------------------------------

@st.cache_data
def load_data():

    anomalies = pd.read_csv(
        ANOMALIES_FILE,
        parse_dates=["date"],
    )

    summary = pd.read_csv(SUMMARY_FILE)

    return anomalies, summary


try:
    anomalies, summary = load_data()

except FileNotFoundError:
    st.error(
        "Required output files were not found. "
        "Please run sales_anomaly_detection.py first."
    )
    st.stop()


# --------------------------------------------------
# 4. Sidebar filters
# --------------------------------------------------

st.sidebar.header("Filters")

min_date = anomalies["date"].min().date()
max_date = anomalies["date"].max().date()

selected_dates = st.sidebar.date_input(
    "Select date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if len(selected_dates) == 2:

    start_date, end_date = selected_dates

    filtered_data = anomalies[
        (anomalies["date"].dt.date >= start_date)
        & (anomalies["date"].dt.date <= end_date)
    ].copy()

else:
    filtered_data = anomalies.copy()


if filtered_data.empty:
    st.warning("No data available for the selected date range.")
    st.stop()


# --------------------------------------------------
# 5. KPI metrics
# --------------------------------------------------

total_days = len(filtered_data)

anomaly_days = int(
    filtered_data["is_anomaly"].sum()
)

normal_days = total_days - anomaly_days

anomaly_percentage = (
    anomaly_days / total_days * 100
)

average_revenue = filtered_data[
    "daily_revenue"
].mean()

st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Days",
    f"{total_days:,}",
)

col2.metric(
    "Anomaly Days",
    f"{anomaly_days:,}",
)

col3.metric(
    "Normal Days",
    f"{normal_days:,}",
)

col4.metric(
    "Anomaly Rate",
    f"{anomaly_percentage:.2f}%",
)

st.metric(
    "Average Daily Revenue",
    f"{average_revenue / 1e9:.2f} B",
)


# --------------------------------------------------
# 6. Daily revenue analysis
# --------------------------------------------------

st.divider()

st.subheader("Daily Revenue Analysis")

anomaly_data = filtered_data[
    filtered_data["is_anomaly"]
].copy()

fig_revenue = px.line(
    filtered_data,
    x="date",
    y="daily_revenue",
    title="Daily Revenue and Detected Anomalies",
    labels={
        "date": "Date",
        "daily_revenue": "Daily Revenue",
    },
)

fig_revenue.add_scatter(
    x=anomaly_data["date"],
    y=anomaly_data["daily_revenue"],
    mode="markers",
    name="Detected Anomalies",
    marker=dict(
        color="red",
        size=9,
        symbol="x",
    ),
)

fig_revenue.update_layout(
    hovermode="x unified",
    xaxis_title="Date",
    yaxis_title="Daily Revenue",
)

st.plotly_chart(
    fig_revenue,
    use_container_width=True,
)


# --------------------------------------------------
# 7. Anomaly distribution
# --------------------------------------------------

st.divider()

st.subheader("Anomaly Distribution")

col1, col2 = st.columns(2)


# Normal vs Anomalous Days

with col1:

    anomaly_counts = (
        filtered_data["is_anomaly"]
        .value_counts()
        .reindex([False, True], fill_value=0)
    )

    distribution_df = pd.DataFrame({
        "Status": ["Normal", "Anomaly"],
        "Days": anomaly_counts.values,
    })

    fig_distribution = px.pie(
        distribution_df,
        names="Status",
        values="Days",
        title="Normal vs Anomalous Days",
        hole=0.4,
        color="Status",
        color_discrete_map={
            "Normal": "steelblue",
            "Anomaly": "red",
        },
    )

    fig_distribution.update_traces(
        textinfo="label+percent+value"
    )

    st.plotly_chart(
        fig_distribution,
        use_container_width=True,
    )


# Revenue vs Daily Orders

with col2:

    fig_orders_scatter = px.scatter(
        filtered_data,
        x="daily_orders",
        y="daily_revenue",
        color="is_anomaly",
        size="unique_customers",
        hover_data=[
            "date",
            "unique_customers",
            "anomaly_score",
        ],
        title="Revenue vs Daily Orders",
        labels={
            "daily_orders": "Daily Orders",
            "daily_revenue": "Daily Revenue",
            "is_anomaly": "Anomaly",
        },
        color_discrete_map={
            False: "steelblue",
            True: "red",
        },
    )

    st.plotly_chart(
        fig_orders_scatter,
        use_container_width=True,
    )


# --------------------------------------------------
# 8. Daily orders analysis
# --------------------------------------------------

st.divider()

st.subheader("Daily Orders Analysis")

fig_daily_orders = px.line(
    filtered_data,
    x="date",
    y="daily_orders",
    title="Daily Orders and Detected Anomalies",
    labels={
        "date": "Date",
        "daily_orders": "Daily Orders",
    },
)

fig_daily_orders.add_scatter(
    x=anomaly_data["date"],
    y=anomaly_data["daily_orders"],
    mode="markers",
    name="Detected Anomalies",
    marker=dict(
        color="red",
        size=9,
        symbol="x",
    ),
)

fig_daily_orders.update_layout(
    hovermode="x unified",
    xaxis_title="Date",
    yaxis_title="Daily Orders",
)

st.plotly_chart(
    fig_daily_orders,
    use_container_width=True,
)


# --------------------------------------------------
# 9. Daily customers analysis
# --------------------------------------------------

st.divider()

st.subheader("Daily Customers Analysis")

fig_daily_customers = px.line(
    filtered_data,
    x="date",
    y="unique_customers",
    title="Daily Unique Customers and Detected Anomalies",
    labels={
        "date": "Date",
        "unique_customers": "Unique Customers",
    },
)

fig_daily_customers.add_scatter(
    x=anomaly_data["date"],
    y=anomaly_data["unique_customers"],
    mode="markers",
    name="Detected Anomalies",
    marker=dict(
        color="red",
        size=9,
        symbol="x",
    ),
)

fig_daily_customers.update_layout(
    hovermode="x unified",
    xaxis_title="Date",
    yaxis_title="Unique Customers",
)

st.plotly_chart(
    fig_daily_customers,
    use_container_width=True,
)


# --------------------------------------------------
# 10. Anomaly details
# --------------------------------------------------

st.divider()

st.subheader("Detected Anomalies")

anomaly_table = anomaly_data.sort_values(
    "anomaly_score"
)

display_columns = [
    "date",
    "daily_revenue",
    "daily_orders",
    "unique_customers",
    "anomaly_score",
]

if anomaly_table.empty:

    st.info("No anomalies detected in this date range.")

else:

    st.dataframe(
        anomaly_table[display_columns],
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# 11. Download report
# --------------------------------------------------

st.divider()

st.subheader("Download Reports")

csv_data = anomaly_table[
    display_columns
].to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="Download Anomaly Report (CSV)",
    data=csv_data,
    file_name="sales_anomaly_report.csv",
    mime="text/csv",
)


# --------------------------------------------------
# 12. Model information
# --------------------------------------------------

with st.expander("About the Anomaly Detection Model"):

    st.write(
        """
        **Algorithm:** Isolation Forest

        **Number of estimators:** 200

        **Contamination:** 0.05

        **Features used:**
        - Daily revenue
        - Daily orders
        - Unique customers
        - Day of week (Sine Encoding)
        - Day of week (Cosine Encoding)

        **Cyclical Encoding:**

        The day of week is represented using sine and cosine
        transformations to preserve its cyclical nature.

        **Anomaly Score:**

        More negative anomaly scores indicate observations
        that are more anomalous.

        Detected anomalies are statistical outliers and
        do not necessarily represent business problems.
        Further investigation is required to identify
        their causes.
        """
    )
