
import sys
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


DB_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "sales"
    / "sarayetel.db"
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="QORVEX | Product Performance",
    page_icon="📦",
    layout="wide"
)


# --------------------------------------------------
# LOAD RAW SALES DATA
# --------------------------------------------------

@st.cache_data
def load_product_sales_data():

    df = load_sales_data()

    with sqlite3.connect(DB_PATH) as conn:
        costs = pd.read_sql_query(
            """
            SELECT product_id, purchase_cost
            FROM product_costs
            """,
            conn
        )

    if costs.empty:
        raise ValueError(
            "No product cost records found in product_costs."
        )

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    df = df.merge(
        costs,
        on="product_id",
        how="left",
        validate="many_to_one"
    )

    if df["purchase_cost"].isna().any():
        missing = df.loc[
            df["purchase_cost"].isna(),
            "product_id"
        ].unique()

        raise ValueError(
            f"Missing purchase costs for product IDs: {missing}"
        )

    invalid_costs = df[
        df["purchase_cost"] >= df["price"]
    ]

    if not invalid_costs.empty:
        raise ValueError(
            "Some products have purchase costs greater than "
            "or equal to their selling prices."
        )

    return df


# --------------------------------------------------
# AGGREGATE PRODUCT PERFORMANCE
# --------------------------------------------------

def calculate_product_performance(sales_df):

    if sales_df.empty:
        return pd.DataFrame()

    product_performance = (
        sales_df.groupby(
            [
                "product_id",
                "category",
                "brand",
                "model_name"
            ],
            as_index=False
        )
        .agg(
            total_orders=("order_id", "count"),
            unique_customers=("customer_id", "nunique"),
            total_revenue=("estimated_sales", "sum"),
            total_cost=("purchase_cost", "sum"),
            average_selling_price=("price", "mean"),
            purchase_cost_per_unit=("purchase_cost", "first")
        )
    )

    # Gross profit
    product_performance["gross_profit"] = (
        product_performance["total_revenue"]
        - product_performance["total_cost"]
    )

    # Gross margin
    product_performance["gross_margin"] = (
        product_performance["gross_profit"]
        / product_performance["total_revenue"]
        * 100
    )

    # Revenue contribution within selected filters
    total_revenue = product_performance["total_revenue"].sum()

    product_performance["revenue_share"] = (
        product_performance["total_revenue"]
        / total_revenue
        * 100
        if total_revenue > 0 else 0
    )

    # Product rankings
    product_performance["revenue_rank"] = (
        product_performance["total_revenue"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    product_performance["gross_profit_rank"] = (
        product_performance["gross_profit"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    product_performance["gross_margin_rank"] = (
        product_performance["gross_margin"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    return product_performance


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

try:
    sales_df = load_product_sales_data()

except Exception as e:
    st.error(f"Could not load product data: {e}")
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("Product Performance Dashboard")

st.caption(
    "QORVEX | SarayeTel - Product Intelligence"
)


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

# Date range filter
min_date = sales_df["order_date"].min().date()
max_date = sales_df["order_date"].max().date()

date_range = st.sidebar.date_input(
    "Order Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:

    start_date, end_date = date_range

    filtered_sales = sales_df[
        (sales_df["order_date"].dt.date >= start_date)
        & (sales_df["order_date"].dt.date <= end_date)
    ].copy()

else:
    filtered_sales = sales_df.copy()


# Category filter
categories = sorted(
    filtered_sales["category"].unique().tolist()
)

selected_categories = st.sidebar.multiselect(
    "Product Categories",
    categories,
    default=categories
)

filtered_sales = filtered_sales[
    filtered_sales["category"].isin(selected_categories)
]


# Brand filter
brands = sorted(
    filtered_sales["brand"].unique().tolist()
)

selected_brands = st.sidebar.multiselect(
    "Brands",
    brands,
    default=brands
)

filtered_sales = filtered_sales[
    filtered_sales["brand"].isin(selected_brands)
]


# --------------------------------------------------
# CALCULATE FILTERED PRODUCT PERFORMANCE
# --------------------------------------------------

filtered_df = calculate_product_performance(
    filtered_sales
)

if filtered_df.empty:
    st.warning(
        "No products found for the selected filters."
    )
    st.stop()


# --------------------------------------------------
# KPI CALCULATIONS
# --------------------------------------------------

total_products = filtered_df["product_id"].nunique()

total_orders = filtered_df["total_orders"].sum()

total_revenue = filtered_df["total_revenue"].sum()

total_cost = filtered_df["total_cost"].sum()

total_gross_profit = (
    total_revenue - total_cost
)

overall_gross_margin = (
    total_gross_profit / total_revenue * 100
    if total_revenue > 0 else 0
)

average_gross_profit = (
    total_gross_profit / total_products
    if total_products > 0 else 0
)


# --------------------------------------------------
# KPI DISPLAY
# --------------------------------------------------

st.subheader("Key Product Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Revenue",
    f"{total_revenue / 1e9:,.2f} B"
)

col2.metric(
    "Gross Profit",
    f"{total_gross_profit / 1e9:,.2f} B"
)

col3.metric(
    "Gross Margin",
    f"{overall_gross_margin:.2f}%"
)

col4.metric(
    "Units Sold",
    f"{total_orders:,}"
)

st.caption(
    f"Products analyzed: {total_products:,} | "
    f"Total estimated purchase cost: {total_cost / 1e9:,.2f} B | "
    f"Average gross profit per product: "
    f"{average_gross_profit / 1e6:,.2f} M"
)

st.info(
    "Purchase costs are synthetic estimates. "
    "Each order record is assumed to represent one unit sold. "
    "Revenue and gross profit are estimates, not actual SarayeTel "
    "financial results. Gross margin is calculated using total "
    "gross profit divided by total revenue."
)


# --------------------------------------------------
# HELPER: PRODUCT LABELS
# --------------------------------------------------

def add_product_label(data):

    data = data.copy()

    data["product_label"] = (
        data["product_id"].astype(str)
        + " | "
        + data["brand"]
        + " - "
        + data["model_name"]
    )

    return data


# --------------------------------------------------
# TOP 10 PRODUCTS BY REVENUE
# --------------------------------------------------

st.divider()

st.subheader("Top 10 Products by Sales Revenue")

top_revenue = add_product_label(
    filtered_df.nlargest(10, "total_revenue")
    .sort_values("total_revenue")
)

fig_revenue = px.bar(
    top_revenue,
    x="total_revenue",
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_orders",
        "total_cost",
        "gross_profit",
        "gross_margin",
        "revenue_share"
    ],
    title="Top 10 Products by Revenue"
)

fig_revenue.update_layout(
    xaxis_title="Estimated Revenue",
    yaxis_title="Product"
)

st.plotly_chart(
    fig_revenue,
    use_container_width=True
)


# --------------------------------------------------
# TOP 10 PRODUCTS BY GROSS PROFIT
# --------------------------------------------------

st.divider()

st.subheader("Top 10 Products by Gross Profit")

top_profit = add_product_label(
    filtered_df.nlargest(10, "gross_profit")
    .sort_values("gross_profit")
)

fig_profit = px.bar(
    top_profit,
    x="gross_profit",
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_revenue",
        "total_cost",
        "gross_margin",
        "total_orders"
    ],
    title="Top 10 Products by Gross Profit"
)

fig_profit.update_layout(
    xaxis_title="Estimated Gross Profit",
    yaxis_title="Product"
)

st.plotly_chart(
    fig_profit,
    use_container_width=True
)


# --------------------------------------------------
# TOP 10 PRODUCTS BY GROSS MARGIN
# --------------------------------------------------

st.divider()

st.subheader("Top 10 Products by Gross Margin")

top_margin = add_product_label(
    filtered_df.nlargest(10, "gross_margin")
    .sort_values("gross_margin")
)

fig_margin = px.bar(
    top_margin,
    x="gross_margin",
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_revenue",
        "gross_profit",
        "total_orders"
    ],
    title="Top 10 Products by Gross Margin"
)

fig_margin.update_layout(
    xaxis_title="Gross Margin (%)",
    yaxis_title="Product"
)

st.plotly_chart(
    fig_margin,
    use_container_width=True
)


# --------------------------------------------------
# BOTTOM 10 PRODUCTS BY GROSS PROFIT
# --------------------------------------------------

st.divider()

st.subheader("Bottom 10 Products by Gross Profit")

bottom_profit = add_product_label(
    filtered_df.nsmallest(10, "gross_profit")
    .sort_values("gross_profit", ascending=False)
)

fig_bottom = px.bar(
    bottom_profit,
    x="gross_profit",
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_revenue",
        "total_cost",
        "gross_margin",
        "total_orders"
    ],
    title="Bottom 10 Products by Gross Profit"
)

fig_bottom.update_layout(
    xaxis_title="Estimated Gross Profit",
    yaxis_title="Product"
)

st.plotly_chart(
    fig_bottom,
    use_container_width=True
)


# --------------------------------------------------
# PRODUCT REVENUE CONTRIBUTION
# --------------------------------------------------

st.divider()

st.subheader("Product Contribution to Total Revenue")

contribution = add_product_label(
    filtered_df.nlargest(10, "revenue_share")
    .sort_values("revenue_share")
)

fig_contribution = px.bar(
    contribution,
    x="revenue_share",
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_revenue",
        "gross_profit",
        "gross_margin",
        "total_orders"
    ],
    title="Top 10 Products by Revenue Contribution"
)

fig_contribution.update_layout(
    xaxis_title="Revenue Contribution (%)",
    yaxis_title="Product"
)

st.plotly_chart(
    fig_contribution,
    use_container_width=True
)


# --------------------------------------------------
# COMPLETE PRODUCT PERFORMANCE TABLE
# --------------------------------------------------

st.divider()

st.subheader("Complete Product Performance")

display_columns = [
    "product_id",
    "category",
    "brand",
    "model_name",
    "total_orders",
    "unique_customers",
    "total_revenue",
    "total_cost",
    "gross_profit",
    "gross_margin",
    "revenue_share",
    "revenue_rank",
    "gross_profit_rank",
    "gross_margin_rank"
]

display_df = filtered_df[display_columns].copy()

display_df = display_df.sort_values(
    "gross_profit",
    ascending=False
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "total_revenue": st.column_config.NumberColumn(
            "Revenue",
            format="%,.0f"
        ),
        "total_cost": st.column_config.NumberColumn(
            "Total Cost",
            format="%,.0f"
        ),
        "gross_profit": st.column_config.NumberColumn(
            "Gross Profit",
            format="%,.0f"
        ),
        "gross_margin": st.column_config.NumberColumn(
            "Gross Margin",
            format="%.2f%%"
        ),
        "revenue_share": st.column_config.NumberColumn(
            "Revenue Share",
            format="%.2f%%"
        ),
        "average_selling_price": st.column_config.NumberColumn(
            "Average Selling Price",
            format="%,.0f"
        ),
        "purchase_cost_per_unit": st.column_config.NumberColumn(
            "Purchase Cost per Unit",
            format="%,.0f"
        )
    }
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.caption(
    "QORVEX | Product Performance Intelligence"
)
