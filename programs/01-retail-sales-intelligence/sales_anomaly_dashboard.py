from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = (
    PROGRAM_DIR
    / "outputs"
    / "program_07_sales_anomaly_detection"
    / "evaluation"
)

ANOMALIES_FILE = OUTPUT_DIR / "daily_sales_anomalies.csv"
SUMMARY_FILE = OUTPUT_DIR / "anomaly_summary.csv"


# --------------------------------------------------
# 2. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="QORVEX | Sales Anomaly Detection",
    page_icon="🔎",
    layout="wide",
)

st.title("Sales Anomaly Detection Dashboard")
st.caption(
    "QORVEX | SarayeTel — Daily anomaly screening using Isolation Forest"
)


# --------------------------------------------------
# 3. Load data
# --------------------------------------------------

@st.cache_data
def load_data():
    if not ANOMALIES_FILE.exists() or not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            "Anomaly output files are missing. Run "
            "sales_anomaly_detection.py first."
        )

    anomalies = pd.read_csv(ANOMALIES_FILE, parse_dates=["date"])
    summary = pd.read_csv(SUMMARY_FILE)

    required_columns = [
        "date",
        "daily_revenue",
        "daily_orders",
        "unique_customers",
        "anomaly_score",
        "is_anomaly",
    ]
    missing = [column for column in required_columns if column not in anomalies.columns]
    if missing:
        raise ValueError(f"Anomaly output is missing columns: {missing}")

    anomalies["is_anomaly"] = (
        anomalies["is_anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )

    if anomalies["is_anomaly"].isna().any():
        raise ValueError("Invalid values found in is_anomaly column.")

    return anomalies, summary


try:
    anomalies, summary = load_data()
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.info("Run the detection script, then refresh this dashboard.")
    st.stop()

if anomalies.empty:
    st.warning("The anomaly output dataset is empty.")
    st.stop()

anomalies = anomalies.sort_values("date").reset_index(drop=True)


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

if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
    filtered_data = anomalies[
        anomalies["date"].dt.date.between(start_date, end_date)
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
anomaly_data = filtered_data[filtered_data["is_anomaly"]].copy()
anomaly_days = len(anomaly_data)
normal_days = total_days - anomaly_days
anomaly_percentage = anomaly_days / total_days * 100
average_revenue = filtered_data["daily_revenue"].mean()

st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Days", f"{total_days:,}")
col2.metric("Anomaly Days", f"{anomaly_days:,}")
col3.metric("Normal Days", f"{normal_days:,}")
col4.metric("Anomaly Rate", f"{anomaly_percentage:.2f}%")

st.metric("Average Daily Revenue", f"{average_revenue:,.0f}")


# --------------------------------------------------
# 6. Daily revenue and anomalies
# --------------------------------------------------

st.divider()
st.subheader("Daily Revenue and Detected Anomalies")

fig_revenue = px.line(
    filtered_data,
    x="date",
    y="daily_revenue",
    title="Daily Revenue",
    labels={"date": "Date", "daily_revenue": "Daily Revenue"},
)

if not anomaly_data.empty:
    fig_revenue.add_scatter(
        x=anomaly_data["date"],
        y=anomaly_data["daily_revenue"],
        mode="markers",
        name="Detected anomalies",
        marker={"color": "red", "size": 9, "symbol": "x"},
    )

fig_revenue.update_layout(
    hovermode="x unified",
    xaxis_title="Date",
    yaxis_title="Daily Revenue",
)
st.plotly_chart(fig_revenue, use_container_width=True)


# --------------------------------------------------
# 7. Anomaly distribution and revenue vs orders
# --------------------------------------------------

st.divider()
st.subheader("Anomaly Distribution")

col1, col2 = st.columns(2)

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
        color_discrete_map={"Normal": "steelblue", "Anomaly": "red"},
    )
    fig_distribution.update_traces(textinfo="label+percent+value")
    st.plotly_chart(fig_distribution, use_container_width=True)

with col2:
    fig_scatter = px.scatter(
        filtered_data,
        x="daily_orders",
        y="daily_revenue",
        color="is_anomaly",
        hover_data=["date", "unique_customers", "anomaly_score"],
        title="Daily Revenue vs Daily Orders",
        labels={
            "daily_orders": "Daily Orders",
            "daily_revenue": "Daily Revenue",
            "is_anomaly": "Anomaly",
        },
        color_discrete_map={False: "steelblue", True: "red"},
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


# --------------------------------------------------
# 8. Daily orders and customers
# --------------------------------------------------

st.divider()
st.subheader("Daily Activity")

col1, col2 = st.columns(2)

with col1:
    fig_orders = px.line(
        filtered_data,
        x="date",
        y="daily_orders",
        title="Daily Unique Orders",
        labels={"date": "Date", "daily_orders": "Unique Orders"},
    )
    if not anomaly_data.empty:
        fig_orders.add_scatter(
            x=anomaly_data["date"],
            y=anomaly_data["daily_orders"],
            mode="markers",
            name="Detected anomalies",
            marker={"color": "red", "size": 8, "symbol": "x"},
        )
    st.plotly_chart(fig_orders, use_container_width=True)

with col2:
    fig_customers = px.line(
        filtered_data,
        x="date",
        y="unique_customers",
        title="Daily Unique Customers",
        labels={"date": "Date", "unique_customers": "Unique Customers"},
    )
    if not anomaly_data.empty:
        fig_customers.add_scatter(
            x=anomaly_data["date"],
            y=anomaly_data["unique_customers"],
            mode="markers",
            name="Detected anomalies",
            marker={"color": "red", "size": 8, "symbol": "x"},
        )
    st.plotly_chart(fig_customers, use_container_width=True)


# --------------------------------------------------
# 9. Anomaly details and download
# --------------------------------------------------

st.divider()
st.subheader("Detected Anomalies")

display_columns = [
    "date",
    "daily_revenue",
    "daily_orders",
    "unique_customers",
    "anomaly_score",
]

if anomaly_data.empty:
    st.info("No anomalies were detected in the selected date range.")
else:
    anomaly_table = anomaly_data.sort_values("anomaly_score")
    st.dataframe(
        anomaly_table[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    csv_data = anomaly_table[display_columns].to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Anomaly Report (CSV)",
        data=csv_data,
        file_name="sales_anomaly_report.csv",
        mime="text/csv",
    )


# --------------------------------------------------
# 10. Model information
# --------------------------------------------------

with st.expander("About the Anomaly Detection Model"):
    st.markdown(
        """
        **Algorithm:** Isolation Forest

        **Number of estimators:** 200

        **Contamination setting:** 5%

        **Source order status:** Fulfilled orders only

        **Analysis grain:** One row per calendar day

        **Features used:**
        - Daily revenue after discounts and before tax
        - Number of unique orders
        - Number of unique customers
        - Day-of-week sine encoding
        - Day-of-week cosine encoding

        **Interpretation:** A detected anomaly is a statistically unusual
        observation, not automatically a business problem or data error.
        The model is an exploratory MVP screening tool and requires
        business review before any operational action.
        """
    )
