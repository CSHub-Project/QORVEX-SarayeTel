
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="QORVEX | Sales Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("Retail Sales Performance Dashboard")
st.caption("QORVEX | SarayeTel - Sales Intelligence")


# --------------------------------------------------
# Load data
# --------------------------------------------------

@st.cache_data
def get_data():
    return load_sales_data()


df = get_data()


# --------------------------------------------------
# Sidebar filters
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

min_date = df["order_date"].min().date()
max_date = df["order_date"].max().date()

date_range = st.sidebar.date_input(
    "Order Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

categories = sorted(df["category"].unique())
selected_categories = st.sidebar.multiselect(
    "Product Categories",
    categories,
    default=categories
)

brands = sorted(df["brand"].unique())
selected_brands = st.sidebar.multiselect(
    "Brands",
    brands,
    default=brands
)


# --------------------------------------------------
# Filter data
# --------------------------------------------------

if len(date_range) == 2:
    start_date, end_date = date_range

    filtered_df = df[
        (df["order_date"].dt.date >= start_date) &
        (df["order_date"].dt.date <= end_date) &
        (df["category"].isin(selected_categories)) &
        (df["brand"].isin(selected_brands))
    ].copy()
else:
    filtered_df = df.iloc[0:0].copy()


if filtered_df.empty:
    st.warning("No data available for the selected filters.")
    st.stop()


# --------------------------------------------------
# KPI calculations
# --------------------------------------------------

total_orders = len(filtered_df)
unique_customers = filtered_df["customer_id"].nunique()
unique_products = filtered_df["product_id"].nunique()
estimated_sales = filtered_df["estimated_sales"].sum()
average_order_value = filtered_df["estimated_sales"].mean()


# --------------------------------------------------
# KPI cards
# --------------------------------------------------

st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Orders", f"{total_orders:,}")
col2.metric("Unique Customers", f"{unique_customers:,}")
col3.metric("Products Sold", f"{unique_products:,}")
col4.metric("Estimated Sales", f"{estimated_sales:,.0f}")

st.metric(
    "Average Order Value",
    f"{average_order_value:,.0f}"
)

st.info(
    "Sales values are estimates based on the current product price "
    "and the assumption that each order record represents one unit."
)


# --------------------------------------------------
# Sales trend
# --------------------------------------------------

st.divider()
st.subheader("Sales Trend")

filtered_df["order_month"] = (
    filtered_df["order_date"].dt.to_period("M").astype(str)
)

monthly_sales = (
    filtered_df.groupby("order_month")["estimated_sales"]
    .sum()
    .reset_index()
)

fig_trend = px.line(
    monthly_sales,
    x="order_month",
    y="estimated_sales",
    markers=True,
    title="Monthly Estimated Sales"
)

st.plotly_chart(fig_trend, use_container_width=True)


# --------------------------------------------------
# Category and brand analysis
# --------------------------------------------------

st.divider()

col1, col2 = st.columns(2)

with col1:
    category_sales = (
        filtered_df.groupby("category")["estimated_sales"]
        .sum()
        .reset_index()
        .sort_values("estimated_sales", ascending=False)
    )

    fig_category = px.bar(
        category_sales,
        x="category",
        y="estimated_sales",
        title="Estimated Sales by Category"
    )

    st.plotly_chart(fig_category, use_container_width=True)


with col2:
    brand_sales = (
        filtered_df.groupby("brand")["estimated_sales"]
        .sum()
        .reset_index()
        .sort_values("estimated_sales", ascending=False)
    )

    fig_brand = px.bar(
        brand_sales,
        x="brand",
        y="estimated_sales",
        title="Estimated Sales by Brand"
    )

    st.plotly_chart(fig_brand, use_container_width=True)


# --------------------------------------------------
# Top 10 products
# --------------------------------------------------

st.divider()
st.subheader("Top 10 Products")

top_products = (
    filtered_df.groupby(
        ["product_id", "brand", "model_name"]
    )
    .agg(
        total_orders=("order_id", "count"),
        estimated_sales=("estimated_sales", "sum")
    )
    .reset_index()
    .sort_values("estimated_sales", ascending=False)
    .head(10)
)

fig_top_products = px.bar(
    top_products.sort_values("estimated_sales"),
    x="estimated_sales",
    y="model_name",
    color="brand",
    orientation="h",
    hover_data=["product_id", "total_orders"],
    title="Top 10 Products by Estimated Sales"
)

st.plotly_chart(
    fig_top_products,
    use_container_width=True
)


# --------------------------------------------------
# Detailed sales table
# --------------------------------------------------

st.divider()
st.subheader("Sales Data")

st.dataframe(
    filtered_df.sort_values("order_date", ascending=False),
    use_container_width=True,
    hide_index=True
)

st.caption("QORVEX | Retail Sales Intelligence")
