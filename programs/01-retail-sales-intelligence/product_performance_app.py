
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data

from product_performance import (
    calculate_product_performance,
    summarize_product_performance,
    group_product_performance,
    calculate_monthly_product_trend,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="QORVEX | Product Performance",
    page_icon="📦",
    layout="wide",
)

st.title("Product Performance Dashboard")
st.caption("QORVEX | SarayeTel - Product Intelligence")


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_product_sales_data():
    df = load_sales_data()

    if df.empty:
        return df

    df = df.copy()
    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="coerce",
    )

    return df


try:
    sales_df = load_product_sales_data()

except Exception as error:
    st.error(f"Could not load product data: {error}")
    st.stop()


if sales_df.empty:
    st.warning("No sales data is available.")
    st.stop()


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

min_date = sales_df["order_date"].min().date()
max_date = sales_df["order_date"].max().date()

date_range = st.sidebar.date_input(
    "Order Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
    st.info("Please select both a start date and an end date.")
    st.stop()

start_date, end_date = date_range

if start_date > end_date:
    st.error("Start date cannot be later than end date.")
    st.stop()

filtered_sales = sales_df[
    sales_df["order_date"].dt.date.between(start_date, end_date)
].copy()


# Order status filter
status_values = sorted(
    filtered_sales["order_status"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)

default_statuses = (
    ["fulfilled"]
    if "fulfilled" in status_values
    else status_values
)

selected_statuses = st.sidebar.multiselect(
    "Order Status",
    options=status_values,
    default=default_statuses,
    help=(
        "Fulfilled orders represent completed sales. "
        "Other statuses may represent pending, partial, or cancelled orders."
    ),
)

filtered_sales = filtered_sales[
    filtered_sales["order_status"].isin(selected_statuses)
]


# Branch filter
if "branch_name" in filtered_sales.columns:
    branch_values = sorted(
        filtered_sales["branch_name"]
        .dropna()
        .unique()
        .tolist()
    )

    selected_branches = st.sidebar.multiselect(
        "Branches",
        options=branch_values,
        default=branch_values,
    )

    filtered_sales = filtered_sales[
        filtered_sales["branch_name"].isin(selected_branches)
    ]


# Category filter
category_values = sorted(
    filtered_sales["category"]
    .dropna()
    .unique()
    .tolist()
)

selected_categories = st.sidebar.multiselect(
    "Product Categories",
    options=category_values,
    default=category_values,
)

filtered_sales = filtered_sales[
    filtered_sales["category"].isin(selected_categories)
]


# Brand filter
brand_values = sorted(
    filtered_sales["brand"]
    .dropna()
    .unique()
    .tolist()
)

selected_brands = st.sidebar.multiselect(
    "Brands",
    options=brand_values,
    default=brand_values,
)

filtered_sales = filtered_sales[
    filtered_sales["brand"].isin(selected_brands)
]


# --------------------------------------------------
# FILTER VALIDATION
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption(
    f"Rows after filters: {len(filtered_sales):,}"
)

if filtered_sales.empty:
    st.warning("No sales records match the selected filters.")
    st.stop()


# --------------------------------------------------
# CURRENCY VALIDATION
# --------------------------------------------------

if "currency_code" in filtered_sales.columns:
    currencies = (
        filtered_sales["currency_code"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if len(currencies) > 1:
        st.error(
            "The selected data contains multiple currencies. "
            "Currency conversion is required before combining financial values."
        )
        st.stop()

    currency_code = currencies[0] if currencies else ""
else:
    currency_code = ""


def money(value):
    return f"{value:,.0f} {currency_code}".strip()


# --------------------------------------------------
# PRODUCT PERFORMANCE CALCULATION
# --------------------------------------------------

try:
    product_df = calculate_product_performance(filtered_sales)
    summary = summarize_product_performance(product_df)

except (ValueError, KeyError) as error:
    st.error(f"Could not calculate product performance: {error}")
    st.stop()


if product_df.empty:
    st.warning("No products found for the selected filters.")
    st.stop()


# --------------------------------------------------
# KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.divider()
st.subheader("Key Product Performance Indicators")

kpi1, kpi2, kpi3 = st.columns(3)
kpi4, kpi5, kpi6 = st.columns(3)

kpi1.metric(
    "Products Analyzed",
    f"{summary['total_products']:,}",
)

kpi2.metric(
    "Unique Orders",
    f"{summary['total_orders']:,.0f}",
)

kpi3.metric(
    "Units Sold",
    f"{summary['total_units_sold']:,.0f}",
)

kpi4.metric(
    "Net Sales",
    money(summary["total_revenue"]),
)

kpi5.metric(
    "Gross Profit",
    money(summary["total_gross_profit"]),
)

kpi6.metric(
    "Gross Margin",
    f"{summary['gross_margin_pct']:.2f}%",
)

st.caption(
    f"Total estimated cost of goods sold: "
    f"{money(summary['total_cost'])} | "
    f"Average revenue per product: "
    f"{money(summary['average_revenue_per_product'])}"
)

st.info(
    "Financial values are based on the sales data and historical "
    "unit-cost snapshots provided by the shared data loader. "
    "Gross profit is calculated before operating expenses. "
    "When non-fulfilled statuses are selected, the results may include "
    "orders that do not represent completed sales."
)


# --------------------------------------------------
# PRODUCT LABEL HELPER
# --------------------------------------------------

def add_product_label(data):
    data = data.copy()

    data["product_label"] = (
        data["product_id"].astype(str)
        + " | "
        + data["brand"].fillna("").astype(str)
        + " - "
        + data["model_name"].fillna("").astype(str)
    )

    return data


# --------------------------------------------------
# PRODUCT RANKINGS
# --------------------------------------------------

st.divider()
st.subheader("Product Rankings")

ranking_metric = st.selectbox(
    "Rank products by",
    options=[
        "Revenue",
        "Units Sold",
        "Gross Profit",
        "Gross Margin",
    ],
)

ranking_columns = {
    "Revenue": ("total_revenue", "Revenue"),
    "Units Sold": ("units_sold", "Units Sold"),
    "Gross Profit": ("total_gross_profit", "Gross Profit"),
    "Gross Margin": ("gross_margin_pct", "Gross Margin (%)"),
}

metric_column, metric_label = ranking_columns[ranking_metric]

ranking_df = add_product_label(
    product_df.nlargest(10, metric_column)
    .sort_values(metric_column, ascending=True)
)

fig_ranking = px.bar(
    ranking_df,
    x=metric_column,
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_orders",
        "units_sold",
        "total_revenue",
        "total_gross_profit",
        "gross_margin_pct",
    ],
    title=f"Top 10 Products by {ranking_metric}",
)

fig_ranking.update_layout(
    xaxis_title=metric_label,
    yaxis_title="Product",
    legend_title="Category",
)

st.plotly_chart(
    fig_ranking,
    use_container_width=True,
)


# --------------------------------------------------
# TOP PRODUCTS BY GROSS PROFIT
# --------------------------------------------------

st.divider()
st.subheader("Top 10 Products by Gross Profit")

top_profit = add_product_label(
    product_df.nlargest(10, "total_gross_profit")
    .sort_values("total_gross_profit", ascending=True)
)

fig_profit = px.bar(
    top_profit,
    x="total_gross_profit",
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_revenue",
        "total_cost",
        "gross_margin_pct",
        "units_sold",
    ],
)

fig_profit.update_layout(
    xaxis_title=f"Gross Profit ({currency_code})",
    yaxis_title="Product",
)

st.plotly_chart(
    fig_profit,
    use_container_width=True,
)


# --------------------------------------------------
# LOWEST PERFORMING PRODUCTS
# --------------------------------------------------

st.divider()
st.subheader("Bottom 10 Products by Gross Profit")

bottom_profit = add_product_label(
    product_df.nsmallest(10, "total_gross_profit")
    .sort_values("total_gross_profit", ascending=False)
)

fig_bottom = px.bar(
    bottom_profit,
    x="total_gross_profit",
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_revenue",
        "total_cost",
        "gross_margin_pct",
        "units_sold",
    ],
)

fig_bottom.update_layout(
    xaxis_title=f"Gross Profit ({currency_code})",
    yaxis_title="Product",
)

st.plotly_chart(
    fig_bottom,
    use_container_width=True,
)


# --------------------------------------------------
# REVENUE CONTRIBUTION
# --------------------------------------------------

st.divider()
st.subheader("Product Contribution to Total Revenue")

contribution = add_product_label(
    product_df.nlargest(10, "revenue_share_pct")
    .sort_values("revenue_share_pct", ascending=True)
)

fig_contribution = px.bar(
    contribution,
    x="revenue_share_pct",
    y="product_label",
    orientation="h",
    color="category",
    hover_data=[
        "total_revenue",
        "total_gross_profit",
        "units_sold",
    ],
)

fig_contribution.update_layout(
    xaxis_title="Revenue Contribution (%)",
    yaxis_title="Product",
)

st.plotly_chart(
    fig_contribution,
    use_container_width=True,
)


# --------------------------------------------------
# CATEGORY PERFORMANCE
# --------------------------------------------------

st.divider()
st.subheader("Category Performance")

category_df = group_product_performance(
    filtered_sales,
    ["category"],
)

fig_category = px.bar(
    category_df.sort_values("total_revenue"),
    x="total_revenue",
    y="category",
    orientation="h",
    color="category",
    hover_data=[
        "total_products",
        "total_orders",
        "units_sold",
        "total_gross_profit",
        "gross_margin_pct",
    ],
)

fig_category.update_layout(
    xaxis_title=f"Net Sales ({currency_code})",
    yaxis_title="Category",
    showlegend=False,
)

st.plotly_chart(
    fig_category,
    use_container_width=True,
)

st.dataframe(
    category_df,
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# BRAND PERFORMANCE
# --------------------------------------------------

st.divider()
st.subheader("Brand Performance")

brand_df = group_product_performance(
    filtered_sales,
    ["brand"],
)

fig_brand = px.bar(
    brand_df.sort_values("total_revenue"),
    x="total_revenue",
    y="brand",
    orientation="h",
    color="brand",
    hover_data=[
        "total_products",
        "total_orders",
        "units_sold",
        "total_gross_profit",
        "gross_margin_pct",
    ],
)

fig_brand.update_layout(
    xaxis_title=f"Net Sales ({currency_code})",
    yaxis_title="Brand",
    showlegend=False,
)

st.plotly_chart(
    fig_brand,
    use_container_width=True,
)

st.dataframe(
    brand_df,
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# MONTHLY PRODUCT SALES TREND
# --------------------------------------------------

st.divider()
st.subheader("Monthly Product Sales Trend")

monthly_df = calculate_monthly_product_trend(filtered_sales)

if not monthly_df.empty:
    fig_monthly = px.line(
        monthly_df,
        x="month",
        y=["total_revenue", "total_gross_profit"],
        markers=True,
        title="Monthly Revenue and Gross Profit",
    )

    fig_monthly.update_layout(
        xaxis_title="Month",
        yaxis_title=f"Amount ({currency_code})",
        legend_title="Metric",
    )

    st.plotly_chart(
        fig_monthly,
        use_container_width=True,
    )

    fig_units = px.bar(
        monthly_df,
        x="month",
        y="units_sold",
        title="Monthly Units Sold",
    )

    fig_units.update_layout(
        xaxis_title="Month",
        yaxis_title="Units Sold",
    )

    st.plotly_chart(
        fig_units,
        use_container_width=True,
    )
else:
    st.info("There is not enough valid date information for a monthly trend.")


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
    "order_item_count",
    "unique_customers",
    "units_sold",
    "total_revenue",
    "total_cost",
    "total_gross_profit",
    "gross_margin_pct",
    "revenue_share_pct",
    "revenue_rank",
    "units_sold_rank",
    "gross_profit_rank",
    "gross_margin_rank",
]

display_df = product_df[display_columns].copy()

display_df = display_df.sort_values(
    "total_revenue",
    ascending=False,
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "product_id": st.column_config.TextColumn("Product ID"),
        "category": st.column_config.TextColumn("Category"),
        "brand": st.column_config.TextColumn("Brand"),
        "model_name": st.column_config.TextColumn("Model"),
        "total_orders": st.column_config.NumberColumn(
            "Unique Orders",
            format="%d",
        ),
        "order_item_count": st.column_config.NumberColumn(
            "Order Item Rows",
            format="%d",
        ),
        "unique_customers": st.column_config.NumberColumn(
            "Unique Customers",
            format="%d",
        ),
        "units_sold": st.column_config.NumberColumn(
            "Units Sold",
            format="%,.0f",
        ),
        "total_revenue": st.column_config.NumberColumn(
            "Net Sales",
            format="%,.0f",
        ),
        "total_cost": st.column_config.NumberColumn(
            "Cost of Goods Sold",
            format="%,.0f",
        ),
        "total_gross_profit": st.column_config.NumberColumn(
            "Gross Profit",
            format="%,.0f",
        ),
        "gross_margin_pct": st.column_config.NumberColumn(
            "Gross Margin",
            format="%.2f%%",
        ),
        "revenue_share_pct": st.column_config.NumberColumn(
            "Revenue Share",
            format="%.2f%%",
        ),
    },
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "QORVEX | Product Performance Intelligence"
)
