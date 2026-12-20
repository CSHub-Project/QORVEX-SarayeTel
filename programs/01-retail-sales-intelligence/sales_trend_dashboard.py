
from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import plotly.express as px

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="QORVEX | Sales Trend Analysis",
    page_icon="📈",
    layout="wide"
)

st.title("Sales Trend Analysis Dashboard")
st.caption("QORVEX | SarayeTel - Retail Sales Intelligence")


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    df = load_sales_data()

    df["order_date"] = pd.to_datetime(
        df["order_date"]
    )

    df["date"] = df["order_date"].dt.date

    df["year_month"] = (
        df["order_date"].dt.to_period("M")
    )

    return df


try:
    df = load_data()

except Exception as e:
    st.error(f"Could not load sales data: {e}")
    st.stop()


# --------------------------------------------------
# SIDEBAR FILTERS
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

if len(date_range) == 2:

    start_date, end_date = date_range

    filtered_df = df[
        (df["order_date"].dt.date >= start_date)
        & (df["order_date"].dt.date <= end_date)
    ].copy()

else:
    filtered_df = df.copy()


# Category filter
categories = sorted(
    filtered_df["category"].unique().tolist()
)

selected_categories = st.sidebar.multiselect(
    "Product Categories",
    categories,
    default=categories
)

filtered_df = filtered_df[
    filtered_df["category"].isin(selected_categories)
]


# Brand filter
brands = sorted(
    filtered_df["brand"].unique().tolist()
)

selected_brands = st.sidebar.multiselect(
    "Brands",
    brands,
    default=brands
)

filtered_df = filtered_df[
    filtered_df["brand"].isin(selected_brands)
]


if filtered_df.empty:
    st.warning("No sales records found for the selected filters.")
    st.stop()


# --------------------------------------------------
# OVERALL SALES KPIs
# --------------------------------------------------

total_orders = filtered_df["order_id"].nunique()

total_revenue = filtered_df["estimated_sales"].sum()

unique_customers = filtered_df["customer_id"].nunique()

average_order_value = (
    total_revenue / total_orders
    if total_orders > 0 else 0
)

total_products = filtered_df["product_id"].nunique()


# --------------------------------------------------
# KPI DISPLAY
# --------------------------------------------------

st.subheader("Key Sales Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Revenue",
    f"{total_revenue / 1e9:,.2f} B"
)

col2.metric(
    "Total Orders",
    f"{total_orders:,}"
)

col3.metric(
    "Unique Customers",
    f"{unique_customers:,}"
)

col4.metric(
    "Average Order Value",
    f"{average_order_value / 1e6:,.2f} M"
)

st.caption(
    f"Products sold: {total_products:,} | "
    f"Average revenue per order: {average_order_value:,.0f}"
)


# --------------------------------------------------
# DAILY SALES TREND
# --------------------------------------------------

st.divider()

st.subheader("Daily Sales Trend")

daily = (
    filtered_df.groupby("date")
    .agg(
        total_revenue=("estimated_sales", "sum"),
        total_orders=("order_id", "nunique")
    )
    .reset_index()
)

fig_daily = px.line(
    daily,
    x="date",
    y="total_revenue",
    markers=True,
    title="Daily Revenue Trend",
    labels={
        "date": "Date",
        "total_revenue": "Revenue"
    }
)

st.plotly_chart(
    fig_daily,
    use_container_width=True
)


# --------------------------------------------------
# MONTHLY SALES TREND
# --------------------------------------------------

st.divider()

st.subheader("Monthly Sales Trend")

monthly = (
    filtered_df.groupby("year_month")
    .agg(
        total_orders=("order_id", "nunique"),
        total_revenue=("estimated_sales", "sum"),
        unique_customers=("customer_id", "nunique")
    )
    .reset_index()
    .sort_values("year_month")
)

monthly["year_month"] = (
    monthly["year_month"].astype(str)
)

monthly["average_order_value"] = (
    monthly["total_revenue"]
    / monthly["total_orders"]
)

col1, col2 = st.columns(2)

with col1:

    fig_monthly_revenue = px.line(
        monthly,
        x="year_month",
        y="total_revenue",
        markers=True,
        title="Monthly Revenue",
        labels={
            "year_month": "Month",
            "total_revenue": "Revenue"
        }
    )

    st.plotly_chart(
        fig_monthly_revenue,
        use_container_width=True
    )

with col2:

    fig_monthly_orders = px.bar(
        monthly,
        x="year_month",
        y="total_orders",
        title="Monthly Orders",
        labels={
            "year_month": "Month",
            "total_orders": "Orders"
        }
    )

    st.plotly_chart(
        fig_monthly_orders,
        use_container_width=True
    )


# --------------------------------------------------
# MONTHLY GROWTH ANALYSIS
# --------------------------------------------------

st.divider()

st.subheader("Monthly Growth Analysis")

# Determine complete months using the full dataset.
# This prevents selected date filters from incorrectly
# changing the completeness of boundary months.

full_min_date = df["order_date"].min().date()
full_max_date = df["order_date"].max().date()

monthly["month_period"] = pd.PeriodIndex(
    monthly["year_month"],
    freq="M"
)

monthly["is_complete_month"] = (
    (
        monthly["month_period"].dt.start_time.dt.date
        >= full_min_date
    )
    &
    (
        monthly["month_period"].dt.end_time.dt.date
        <= full_max_date
    )
)

revenue_growth = (
    monthly["total_revenue"].pct_change(fill_method=None)
    * 100
)

orders_growth = (
    monthly["total_orders"].pct_change(fill_method=None)
    * 100
)

comparable_months = (
    monthly["is_complete_month"]
    & monthly["is_complete_month"].shift(
        1,
        fill_value=False
    )
)

monthly["revenue_growth_pct"] = (
    revenue_growth.where(comparable_months)
)

monthly["orders_growth_pct"] = (
    orders_growth.where(comparable_months)
)

growth_df = monthly.dropna(
    subset=["revenue_growth_pct"]
).copy()

if not growth_df.empty:

    col1, col2 = st.columns(2)

    with col1:

        fig_revenue_growth = px.bar(
            growth_df,
            x="year_month",
            y="revenue_growth_pct",
            title="Monthly Revenue Growth",
            labels={
                "year_month": "Month",
                "revenue_growth_pct": "Growth (%)"
            }
        )

        fig_revenue_growth.add_hline(
            y=0,
            line_dash="dash"
        )

        st.plotly_chart(
            fig_revenue_growth,
            use_container_width=True
        )

    with col2:

        fig_orders_growth = px.bar(
            growth_df,
            x="year_month",
            y="orders_growth_pct",
            title="Monthly Order Growth",
            labels={
                "year_month": "Month",
                "orders_growth_pct": "Growth (%)"
            }
        )

        fig_orders_growth.add_hline(
            y=0,
            line_dash="dash"
        )

        st.plotly_chart(
            fig_orders_growth,
            use_container_width=True
        )

else:
    st.info(
        "Not enough consecutive complete months "
        "to calculate monthly growth for this selection."
    )

# Monthly summary table
growth_display = monthly[
    [
        "year_month",
        "total_orders",
        "total_revenue",
        "unique_customers",
        "average_order_value",
        "revenue_growth_pct",
        "orders_growth_pct"
    ]
].copy()

st.dataframe(
    growth_display,
    use_container_width=True,
    hide_index=True,
    column_config={
        "year_month": "Month",
        "total_orders": "Orders",
        "total_revenue": st.column_config.NumberColumn(
            "Revenue",
            format="%,.0f"
        ),
        "unique_customers": "Unique Customers",
        "average_order_value": st.column_config.NumberColumn(
            "Average Order Value",
            format="%,.0f"
        ),
        "revenue_growth_pct": st.column_config.NumberColumn(
            "Revenue Growth",
            format="%.2f%%"
        ),
        "orders_growth_pct": st.column_config.NumberColumn(
            "Orders Growth",
            format="%.2f%%"
        )
    }
)


# --------------------------------------------------
# CATEGORY SALES TRENDS
# --------------------------------------------------

st.divider()

st.subheader("Category Sales Trends")

category_monthly = (
    filtered_df.groupby(
        ["year_month", "category"]
    )
    .agg(
        total_revenue=("estimated_sales", "sum"),
        total_orders=("order_id", "nunique")
    )
    .reset_index()
)

category_monthly["year_month"] = (
    category_monthly["year_month"].astype(str)
)

fig_category = px.line(
    category_monthly,
    x="year_month",
    y="total_revenue",
    color="category",
    markers=True,
    title="Monthly Revenue by Category",
    labels={
        "year_month": "Month",
        "total_revenue": "Revenue",
        "category": "Category"
    }
)

st.plotly_chart(
    fig_category,
    use_container_width=True
)


# --------------------------------------------------
# BRAND SALES TRENDS
# --------------------------------------------------

st.divider()

st.subheader("Brand Sales Trends")

brand_monthly = (
    filtered_df.groupby(
        ["year_month", "brand"]
    )
    .agg(
        total_revenue=("estimated_sales", "sum"),
        total_orders=("order_id", "nunique")
    )
    .reset_index()
)

brand_monthly["year_month"] = (
    brand_monthly["year_month"].astype(str)
)

fig_brand = px.line(
    brand_monthly,
    x="year_month",
    y="total_revenue",
    color="brand",
    markers=True,
    title="Monthly Revenue by Brand",
    labels={
        "year_month": "Month",
        "total_revenue": "Revenue",
        "brand": "Brand"
    }
)

st.plotly_chart(
    fig_brand,
    use_container_width=True
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.info(
    "Note: This dashboard uses synthetic sales data. "
    "Revenue is estimated, and each order record is "
    "assumed to represent one unit sold. "
    "Seasonality and growth patterns should be treated "
    "as preliminary because the dataset covers only "
    "approximately one year."
)

st.caption(
    "QORVEX | Sales Trend Intelligence"
)
