
from pathlib import Path
import sys

import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from shared.load_sales_data import load_sales_data


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Branch & Staff Performance",
    page_icon="🏬",
    layout="wide"
)

st.title("🏬 Branch & Sales Staff Performance")
st.caption("Sales performance analysis across branches and sales staff")

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():

    sales = load_sales_data()

    db_path = ROOT_DIR / "datasets" / "sales" / "sarayetel.db"

    import sqlite3

    with sqlite3.connect(db_path) as conn:

        assignments = pd.read_sql_query("""
            SELECT
                oa.order_id,
                oa.branch_id,
                b.branch_name,
                b.city,
                oa.staff_id,
                s.staff_name
            FROM order_assignments oa
            JOIN branches b
                ON oa.branch_id = b.branch_id
            JOIN sales_staff s
                ON oa.staff_id = s.staff_id
        """, conn)

        costs = pd.read_sql_query("""
            SELECT product_id, purchase_cost
            FROM product_costs
        """, conn)

    df = sales.merge(
        assignments,
        on="order_id",
        how="inner"
    )

    df = df.merge(
        costs,
        on="product_id",
        how="left"
    )

    df["total_cost"] = df["purchase_cost"]
    df["gross_profit"] = (
        df["estimated_sales"] - df["total_cost"]
    )

    return df


try:
    df = load_data()

except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()



# --------------------------------------------------
# FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

# Date range filter
df["order_date"] = pd.to_datetime(df["order_date"])

min_date = df["order_date"].min().date()
max_date = df["order_date"].max().date()

date_range = st.sidebar.date_input(
    "Order Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

filtered_df = df.copy()

if len(date_range) == 2:

    start_date, end_date = date_range

    filtered_df = filtered_df[
        (filtered_df["order_date"].dt.date >= start_date) &
        (filtered_df["order_date"].dt.date <= end_date)
    ]

# Branch filter
branches = ["All"] + sorted(
    filtered_df["branch_name"].unique().tolist()
)

selected_branch = st.sidebar.selectbox(
    "Branch",
    branches
)

if selected_branch != "All":
    filtered_df = filtered_df[
        filtered_df["branch_name"] == selected_branch
    ]

# Sales staff filter
staff_options = ["All"] + sorted(
    filtered_df["staff_name"].unique().tolist()
)

selected_staff = st.sidebar.selectbox(
    "Sales Staff",
    staff_options
)

if selected_staff != "All":
    filtered_df = filtered_df[
        filtered_df["staff_name"] == selected_staff
    ]


# --------------------------------------------------
# KPI CALCULATIONS
# --------------------------------------------------

total_orders = filtered_df["order_id"].nunique()

total_revenue = filtered_df["estimated_sales"].sum()

total_cost = filtered_df["total_cost"].sum()

gross_profit = filtered_df["gross_profit"].sum()

gross_margin = (
    gross_profit / total_revenue * 100
    if total_revenue > 0 else 0
)

unique_customers = filtered_df["customer_id"].nunique()


# --------------------------------------------------
# KPI DISPLAY
# --------------------------------------------------

st.subheader("Overall Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Orders",
    f"{total_orders:,}"
)

col2.metric(
    "Unique Customers",
    f"{unique_customers:,}"
)

col3.metric(
    "Total Revenue",
    f"{total_revenue / 1e9:,.2f} B"
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Total Cost",
    f"{total_cost / 1e9:,.2f} B"
)

col5.metric(
    "Gross Profit",
    f"{gross_profit / 1e9:,.2f} B"
)

col6.metric(
    "Gross Margin",
    f"{gross_margin:.2f}%"
)


st.divider()


# --------------------------------------------------
# BRANCH PERFORMANCE
# --------------------------------------------------

st.subheader("Branch Performance")

branch_df = (
    filtered_df
    .groupby(["branch_id", "branch_name", "city"])
    .agg(
        total_orders=("order_id", "nunique"),
        unique_customers=("customer_id", "nunique"),
        revenue=("estimated_sales", "sum"),
        total_cost=("total_cost", "sum"),
        gross_profit=("gross_profit", "sum")
    )
    .reset_index()
)

branch_df["gross_margin"] = (
    branch_df["gross_profit"] /
    branch_df["revenue"] * 100
)

branch_df["revenue_share"] = (
    branch_df["revenue"] /
    branch_df["revenue"].sum() * 100
)

branch_df["gross_profit"] = branch_df["gross_profit"] / 1e9
branch_df["revenue"] = branch_df["revenue"] / 1e9

if not branch_df.empty:

    fig_branch = px.bar(
        branch_df.sort_values("revenue", ascending=False),
        x="branch_name",
        y="revenue",
        color="branch_name",
        text_auto=".2f",
        title="Revenue by Branch",
        labels={
            "branch_name": "Branch",
            "revenue": "Revenue (Billion)"
        }
    )

    st.plotly_chart(fig_branch, use_container_width=True)

    fig_margin = px.bar(
        branch_df.sort_values("gross_margin", ascending=False),
        x="branch_name",
        y="gross_margin",
        color="branch_name",
        title="Gross Margin by Branch",
        labels={
            "branch_name": "Branch",
            "gross_margin": "Gross Margin (%)"
        }
    )

    st.plotly_chart(fig_margin, use_container_width=True)

    display_branch = branch_df.copy()

    display_branch["revenue"] = display_branch["revenue"].map(
        lambda x: f"{x:,.2f}"
    )

    display_branch["gross_profit"] = display_branch["gross_profit"].map(
        lambda x: f"{x:,.2f}"
    )

    display_branch["gross_margin"] = display_branch["gross_margin"].map(
        lambda x: f"{x:.2f}%"
    )

    display_branch["revenue_share"] = display_branch["revenue_share"].map(
        lambda x: f"{x:.2f}%"
    )

    st.dataframe(
        display_branch,
        use_container_width=True,
        hide_index=True
    )


st.divider()


# --------------------------------------------------
# STAFF PERFORMANCE
# --------------------------------------------------

st.subheader("Sales Staff Performance")

staff_df = (
    filtered_df
    .groupby(["staff_id", "staff_name", "branch_name"])
    .agg(
        total_orders=("order_id", "nunique"),
        unique_customers=("customer_id", "nunique"),
        revenue=("estimated_sales", "sum"),
        total_cost=("total_cost", "sum"),
        gross_profit=("gross_profit", "sum")
    )
    .reset_index()
)

staff_df["gross_margin"] = (
    staff_df["gross_profit"] /
    staff_df["revenue"] * 100
)

staff_df["gross_profit"] = staff_df["gross_profit"] / 1e9
staff_df["revenue"] = staff_df["revenue"] / 1e9

if not staff_df.empty:

    fig_staff = px.bar(
        staff_df.sort_values("revenue", ascending=False),
        x="staff_name",
        y="revenue",
        color="branch_name",
        title="Revenue by Sales Staff",
        labels={
            "staff_name": "Sales Staff",
            "revenue": "Revenue (Billion)",
            "branch_name": "Branch"
        }
    )

    st.plotly_chart(fig_staff, use_container_width=True)

    fig_staff_margin = px.bar(
        staff_df.sort_values("gross_margin", ascending=False),
        x="staff_name",
        y="gross_margin",
        color="branch_name",
        title="Gross Margin by Sales Staff",
        labels={
            "staff_name": "Sales Staff",
            "gross_margin": "Gross Margin (%)",
            "branch_name": "Branch"
        }
    )

    st.plotly_chart(fig_staff_margin, use_container_width=True)

    display_staff = staff_df.copy()

    display_staff["revenue"] = display_staff["revenue"].map(
        lambda x: f"{x:,.2f}"
    )

    display_staff["gross_profit"] = display_staff["gross_profit"].map(
        lambda x: f"{x:,.2f}"
    )

    display_staff["gross_margin"] = display_staff["gross_margin"].map(
        lambda x: f"{x:.2f}%"
    )

    st.dataframe(
        display_staff,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# DATA DISCLAIMER
# --------------------------------------------------

st.divider()

st.info(
    "Note: This dashboard uses synthetic sales, cost, "
    "branch and staff assignment data. Results demonstrate "
    "analytical capabilities and do not represent actual "
    "SarayeTel business performance."
)
