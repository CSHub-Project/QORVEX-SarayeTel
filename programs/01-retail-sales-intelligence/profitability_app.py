
"""Streamlit dashboard for Program 02: Profitability Analysis."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------
# Project paths and imports
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = Path(__file__).resolve().parent

for path in (PROJECT_ROOT, PROGRAM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from shared.load_sales_data import load_sales_data
from profitability_analysis import (
    calculate_profitability,
    group_profitability,
    summarize_profitability,
)

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="QORVEX | Profitability Analysis",
    page_icon="💰",
    layout="wide",
)

st.title("Profitability Analysis")
st.caption("QORVEX | SarayeTel · Retail Sales Intelligence")

# --------------------------------------------------
# Custom styling
# --------------------------------------------------

st.markdown(
    """
    <style>
    /* KPI values: smaller font and full number visibility */
    [data-testid="stMetricValue"] {
        font-size: clamp(16px, 1.45vw, 25px);
        white-space: normal !important;
        overflow-wrap: anywhere;
        word-break: break-word;
        line-height: 1.3;
    }

    [data-testid="stMetricLabel"] {
        font-size: 14px;
    }

    [data-testid="stMetricDelta"] {
        font-size: 12px;
    }

    /* Improve chart and table spacing */
    div[data-testid="stPlotlyChart"] {
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Data loading
# --------------------------------------------------

@st.cache_data(show_spinner="Loading profitability data...")
def get_data():
    raw_data = load_sales_data()
    return calculate_profitability(raw_data)


try:
    df = get_data()

except Exception as exc:
    st.error(f"Unable to load profitability data: {exc}")
    st.stop()


if df.empty:
    st.warning("No order-line data is available.")
    st.stop()


# --------------------------------------------------
# Currency validation
# --------------------------------------------------

currencies = sorted(
    df["currency_code"].dropna().unique().tolist()
)

if len(currencies) != 1:
    st.error(
        "Multiple currencies are present. "
        "Define an FX conversion policy before aggregating monetary values."
    )
    st.stop()

currency = currencies[0]

# --------------------------------------------------
# Sidebar filters
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

min_date = df["order_date"].min().date()
max_date = df["order_date"].max().date()

date_range = st.sidebar.date_input(
    "Order date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

statuses = sorted(
    df["order_status"].dropna().unique().tolist()
)

default_statuses = (
    ["fulfilled"] if "fulfilled" in statuses else statuses
)

selected_statuses = st.sidebar.multiselect(
    "Order status",
    statuses,
    default=default_statuses,
)

categories = sorted(
    df["category"].dropna().unique().tolist()
)

selected_categories = st.sidebar.multiselect(
    "Product categories",
    categories,
    default=categories,
)

brands = sorted(
    df["brand"].dropna().unique().tolist()
)

selected_brands = st.sidebar.multiselect(
    "Brands",
    brands,
    default=brands,
)

branches = (
    df[["branch_id", "branch_name"]]
    .dropna()
    .drop_duplicates()
    .sort_values("branch_name")
)

branch_map = {
    f"{row.branch_name} ({row.branch_id})": int(row.branch_id)
    for row in branches.itertuples(index=False)
}

selected_branch_labels = st.sidebar.multiselect(
    "Branches",
    list(branch_map.keys()),
    default=list(branch_map.keys()),
)

selected_branch_ids = [
    branch_map[label]
    for label in selected_branch_labels
]

# --------------------------------------------------
# Apply filters
# --------------------------------------------------

if len(date_range) == 2:

    start_date, end_date = date_range

    mask = (
        df["order_date"].dt.date.between(
            start_date,
            end_date,
        )
        & df["order_status"].isin(selected_statuses)
        & df["category"].isin(selected_categories)
        & df["brand"].isin(selected_brands)
        & df["branch_id"].isin(selected_branch_ids)
    )

    filtered = df.loc[mask].copy()

else:
    filtered = df.iloc[0:0].copy()


if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# --------------------------------------------------
# KPI calculations
# --------------------------------------------------

summary = summarize_profitability(filtered)

# --------------------------------------------------
# KPI Dashboard
# --------------------------------------------------

st.subheader("Profitability KPIs")

st.caption(
    f"All monetary values are displayed in {currency}."
)

# First row
cols = st.columns(5)

cols[0].metric(
    "Orders",
    f"{summary['order_count']:,}",
)

cols[1].metric(
    "Net sales",
    f"{summary['net_sales']:,.0f}",
)

cols[2].metric(
    "Cost of goods sold",
    f"{summary['cost_of_goods_sold']:,.0f}",
)

cols[3].metric(
    "Gross profit",
    f"{summary['gross_profit']:,.0f}",
)

cols[4].metric(
    "Gross margin",
    f"{summary['gross_margin_pct']:.2f}%",
)

# Second row
cols2 = st.columns(4)

cols2[0].metric(
    "Gross sales",
    f"{summary['gross_sales']:,.0f}",
)

cols2[1].metric(
    "Discounts",
    f"{summary['discounts']:,.0f}",
)

cols2[2].metric(
    "Units sold",
    f"{summary['units_sold']:,.3f}".rstrip("0").rstrip("."),
)

cols2[3].metric(
    "Customers",
    f"{summary['customer_count']:,}",
)

# --------------------------------------------------
# Methodology note
# --------------------------------------------------

st.info(
    "This dashboard presents estimated gross profitability based on "
    "order-line snapshots. Net sales are calculated after line discounts "
    "and before tax. Cost of goods sold uses the unit cost captured at "
    "the time of sale. Gross profit excludes operating expenses, payment "
    "fees and other overhead. Fulfilled orders are selected by default. "
    "Including non-fulfilled orders changes the analysis from realized "
    "sales to an order-book estimate."
)

st.divider()

# --------------------------------------------------
# Profitability by Category
# --------------------------------------------------

st.subheader("Profitability by Product Category")

category_data = group_profitability(
    filtered,
    ["category"],
).sort_values(
    "gross_profit",
    ascending=True,
)

fig_category = px.bar(
    category_data,
    x="gross_profit",
    y="category",
    orientation="h",
    color="gross_margin_pct",
    color_continuous_scale="RdYlGn",
    hover_data=[
        "orders",
        "units_sold",
        "net_sales",
        "cost_of_goods_sold",
        "gross_margin_pct",
    ],
    labels={
        "gross_profit": f"Gross profit ({currency})",
        "category": "Category",
        "gross_margin_pct": "Gross margin (%)",
    },
)

fig_category.update_layout(
    xaxis_title=f"Gross profit ({currency})",
    yaxis_title="Category",
)

st.plotly_chart(
    fig_category,
    use_container_width=True,
)

st.divider()

# --------------------------------------------------
# Profitability by Brand and Branch
# --------------------------------------------------

left, right = st.columns(2)

with left:

    st.subheader("Profitability by Brand")

    brand_data = group_profitability(
        filtered,
        ["brand"],
    ).sort_values(
        "gross_profit",
        ascending=True,
    )

    fig_brand = px.bar(
        brand_data,
        x="gross_profit",
        y="brand",
        orientation="h",
        color="gross_margin_pct",
        color_continuous_scale="RdYlGn",
        hover_data=[
            "orders",
            "units_sold",
            "net_sales",
            "cost_of_goods_sold",
            "gross_margin_pct",
        ],
        labels={
            "gross_profit": f"Gross profit ({currency})",
            "brand": "Brand",
            "gross_margin_pct": "Gross margin (%)",
        },
    )

    fig_brand.update_layout(
        xaxis_title=f"Gross profit ({currency})",
        yaxis_title="Brand",
    )

    st.plotly_chart(
        fig_brand,
        use_container_width=True,
    )


with right:

    st.subheader("Profitability by Branch")

    branch_data = group_profitability(
        filtered,
        ["branch_name"],
    ).sort_values(
        "gross_profit",
        ascending=True,
    )

    fig_branch = px.bar(
        branch_data,
        x="gross_profit",
        y="branch_name",
        orientation="h",
        color="gross_margin_pct",
        color_continuous_scale="RdYlGn",
        hover_data=[
            "orders",
            "units_sold",
            "net_sales",
            "cost_of_goods_sold",
            "gross_margin_pct",
        ],
        labels={
            "gross_profit": f"Gross profit ({currency})",
            "branch_name": "Branch",
            "gross_margin_pct": "Gross margin (%)",
        },
    )

    fig_branch.update_layout(
        xaxis_title=f"Gross profit ({currency})",
        yaxis_title="Branch",
    )

    st.plotly_chart(
        fig_branch,
        use_container_width=True,
    )

st.divider()

# --------------------------------------------------
# Top 10 Products by Gross Profit
# --------------------------------------------------

st.subheader("Top 10 Products by Gross Profit")

product_data = group_profitability(
    filtered,
    [
        "product_id",
        "sku",
        "model_name",
        "brand",
        "category",
    ],
)

top_products = (
    product_data
    .nlargest(10, "gross_profit")
    .sort_values("gross_profit", ascending=True)
)

fig_products = px.bar(
    top_products,
    x="gross_profit",
    y="model_name",
    color="brand",
    orientation="h",
    hover_data=[
        "sku",
        "category",
        "orders",
        "units_sold",
        "net_sales",
        "cost_of_goods_sold",
        "gross_margin_pct",
    ],
    labels={
        "gross_profit": f"Gross profit ({currency})",
        "model_name": "Product",
    },
)

fig_products.update_layout(
    xaxis_title=f"Gross profit ({currency})",
    yaxis_title="Product",
)

st.plotly_chart(
    fig_products,
    use_container_width=True,
)

st.divider()

# --------------------------------------------------
# Monthly Gross Profit Trend
# --------------------------------------------------

st.subheader("Monthly Gross Profit Trend")

monthly_data = (
    filtered.assign(
        month=filtered["order_date"]
        .dt.to_period("M")
        .astype(str)
    )
    .groupby("month", as_index=False)
    .agg(
        net_sales=("estimated_sales", "sum"),
        cost_of_goods_sold=("purchase_cost", "sum"),
        gross_profit=("gross_profit", "sum"),
    )
)

fig_monthly = px.line(
    monthly_data,
    x="month",
    y=[
        "net_sales",
        "cost_of_goods_sold",
        "gross_profit",
    ],
    markers=True,
    labels={
        "value": f"Amount ({currency})",
        "month": "Month",
        "variable": "Measure",
    },
)

fig_monthly.update_layout(
    xaxis_title="Month",
    yaxis_title=f"Amount ({currency})",
)

st.plotly_chart(
    fig_monthly,
    use_container_width=True,
)

st.divider()

# --------------------------------------------------
# Detailed Order-Line Profitability
# --------------------------------------------------

st.subheader("Detailed Order-Line Profitability")

display_columns = [
    "order_number",
    "order_date",
    "order_status",
    "branch_name",
    "brand",
    "category",
    "sku",
    "model_name",
    "quantity",
    "price",
    "gross_sales",
    "discount_amount",
    "estimated_sales",
    "unit_purchase_cost",
    "purchase_cost",
    "gross_profit",
    "gross_margin_pct",
]

display_columns = [
    column
    for column in display_columns
    if column in filtered.columns
]

st.dataframe(
    filtered[display_columns].sort_values(
        "order_date",
        ascending=False,
    ),
    use_container_width=True,
    hide_index=True,
)

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.caption(
    "QORVEX | Program 02 · Profitability Analysis"
)
