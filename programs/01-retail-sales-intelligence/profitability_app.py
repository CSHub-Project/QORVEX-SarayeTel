
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px


DB_PATH = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "sales"
    / "sarayetel.db"
)


st.set_page_config(
    page_title="QORVEX | Profitability Analysis",
    page_icon="💰",
    layout="wide"
)


@st.cache_data
def load_data():

    query = """
    SELECT
        o.order_id,
        o.customer_id,
        o.order_date,
        p.product_id,
        p.category,
        p.brand,
        p.model_name,
        p.price AS selling_price,
        pc.purchase_cost

    FROM orders o

    JOIN products p
        ON o.product_id = p.product_id

    JOIN product_costs pc
        ON p.product_id = pc.product_id
    """

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)

    df["order_date"] = pd.to_datetime(df["order_date"])

    df["gross_profit"] = (
        df["selling_price"] - df["purchase_cost"]
    )

    return df


df = load_data()


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("Product Profitability Dashboard")
st.caption("QORVEX | SarayeTel - Profitability Intelligence")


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
# Apply filters
# --------------------------------------------------

if len(date_range) == 2:

    start_date, end_date = date_range

    filtered_df = df[
        (df["order_date"].dt.date >= start_date)
        & (df["order_date"].dt.date <= end_date)
        & (df["category"].isin(selected_categories))
        & (df["brand"].isin(selected_brands))
    ].copy()

else:
    filtered_df = df.iloc[0:0].copy()


if filtered_df.empty:
    st.warning("No data available for the selected filters.")
    st.stop()


# --------------------------------------------------
# Calculate KPIs
# --------------------------------------------------

total_revenue = filtered_df["selling_price"].sum()

total_cost = filtered_df["purchase_cost"].sum()

gross_profit = filtered_df["gross_profit"].sum()

gross_margin = (
    gross_profit / total_revenue * 100
    if total_revenue else 0
)

total_orders = len(filtered_df)


# --------------------------------------------------
# KPI Cards
# --------------------------------------------------

st.subheader("Key Profitability Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Estimated Revenue",
    f"{total_revenue / 1e9:,.2f} B"
)

col2.metric(
    "Estimated Cost",
    f"{total_cost / 1e9:,.2f} B"
)

col3.metric(
    "Gross Profit",
    f"{gross_profit / 1e9:,.2f} B"
)

col4.metric(
    "Gross Margin",
    f"{gross_margin:.2f}%"
)

st.caption(f"Total Orders: {total_orders:,}")

st.info(
    "Purchase costs are synthetic estimates. "
    "Each order record is assumed to represent one unit. "
    "This dashboard is a prototype, not actual SarayeTel financial reporting."
)


# --------------------------------------------------
# Profitability by Category
# --------------------------------------------------

st.divider()

st.subheader("Profitability by Category")

category_analysis = (
    filtered_df.groupby("category")
    .agg(
        revenue=("selling_price", "sum"),
        cost=("purchase_cost", "sum"),
        gross_profit=("gross_profit", "sum")
    )
    .reset_index()
)

category_analysis["gross_margin"] = (
    category_analysis["gross_profit"]
    / category_analysis["revenue"] * 100
)

fig_category = px.bar(
    category_analysis.sort_values("gross_profit"),
    x="gross_profit",
    y="category",
    orientation="h",
    color="gross_margin",
    hover_data=["revenue", "cost", "gross_margin"],
    title="Gross Profit by Category"
)

st.plotly_chart(
    fig_category,
    use_container_width=True
)


# --------------------------------------------------
# Profitability by Brand
# --------------------------------------------------

st.divider()

st.subheader("Profitability by Brand")

brand_analysis = (
    filtered_df.groupby("brand")
    .agg(
        revenue=("selling_price", "sum"),
        cost=("purchase_cost", "sum"),
        gross_profit=("gross_profit", "sum")
    )
    .reset_index()
)

brand_analysis["gross_margin"] = (
    brand_analysis["gross_profit"]
    / brand_analysis["revenue"] * 100
)

fig_brand = px.bar(
    brand_analysis.sort_values("gross_profit"),
    x="gross_profit",
    y="brand",
    orientation="h",
    color="gross_margin",
    hover_data=["revenue", "cost", "gross_margin"],
    title="Gross Profit by Brand"
)

st.plotly_chart(
    fig_brand,
    use_container_width=True
)


# --------------------------------------------------
# Top 10 Products by Gross Profit
# --------------------------------------------------

st.divider()

st.subheader("Top 10 Products by Gross Profit")

product_analysis = (
    filtered_df.groupby(
        ["product_id", "brand", "model_name"]
    )
    .agg(
        revenue=("selling_price", "sum"),
        cost=("purchase_cost", "sum"),
        gross_profit=("gross_profit", "sum"),
        total_orders=("order_id", "count")
    )
    .reset_index()
)

product_analysis["gross_margin"] = (
    product_analysis["gross_profit"]
    / product_analysis["revenue"] * 100
)

top_products = (
    product_analysis
    .nlargest(10, "gross_profit")
    .sort_values("gross_profit")
)

fig_products = px.bar(
    top_products,
    x="gross_profit",
    y="model_name",
    color="brand",
    orientation="h",
    hover_data=[
        "product_id",
        "revenue",
        "cost",
        "total_orders",
        "gross_margin"
    ],
    title="Top 10 Products by Gross Profit"
)

st.plotly_chart(
    fig_products,
    use_container_width=True
)


# --------------------------------------------------
# Detailed Profitability Table
# --------------------------------------------------

st.divider()

st.subheader("Detailed Product Profitability")

st.dataframe(
    product_analysis.sort_values(
        "gross_profit",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)


st.caption("QORVEX | Retail Profitability Intelligence")
