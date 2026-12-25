
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sales_trend_analysis import (
    prepare_sales_data,
    calculate_daily_trends,
    calculate_weekly_trends,
    calculate_monthly_trends,
    calculate_category_trends,
    calculate_brand_trends,
    calculate_branch_trends,
    calculate_channel_trends,
    calculate_sales_summary,
    export_trend_reports,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="QORVEX | Sales Trend Analysis",
    page_icon="📈",
    layout="wide",
)

st.title("Sales Trend Analysis")
st.caption("QORVEX | SarayeTel - Retail Sales Intelligence")


# --------------------------------------------------
# FORMATTING HELPERS
# --------------------------------------------------

def format_money(value):
    return f"{value:,.0f}"


def format_number(value):
    return f"{value:,.0f}"


def show_empty_message():
    st.info(
        "No sales records match the selected filters. "
        "Please change the filter selections."
    )


def metric_chart(
    data,
    x,
    y,
    title,
    y_label,
    color=None,
):
    if data.empty:
        st.info("No data available for this chart.")
        return

    fig = px.line(
        data,
        x=x,
        y=y,
        color=color,
        markers=True,
        title=title,
    )

    fig.update_layout(
        xaxis_title="Period",
        yaxis_title=y_label,
        hovermode="x unified",
        legend_title_text="",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


def grouped_bar_chart(
    data,
    x,
    y,
    title,
    x_label,
    y_label,
):
    if data.empty:
        st.info("No data available for this chart.")
        return

    fig = px.bar(
        data,
        x=x,
        y=y,
        color=x,
        title=title,
        text_auto=".2s",
    )

    fig.update_layout(
        xaxis_title=x_label,
        yaxis_title=y_label,
        showlegend=False,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data(show_spinner="Loading sales data...")
def load_data():
    return prepare_sales_data()


try:
    original_df = load_data()

except Exception as exc:
    st.error(f"Unable to load sales data: {exc}")
    st.stop()


if original_df.empty:
    st.warning("The sales dataset is empty.")
    st.stop()


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

min_date = original_df["order_date"].min().date()
max_date = original_df["order_date"].max().date()

selected_dates = st.sidebar.date_input(
    "Order Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if (
    not isinstance(selected_dates, (tuple, list))
    or len(selected_dates) != 2
):
    st.warning("Please select both a start date and an end date.")
    st.stop()

start_date, end_date = selected_dates

if start_date > end_date:
    st.error("Start date cannot be later than end date.")
    st.stop()


# Order status
if "order_status" in original_df.columns:
    status_options = sorted(
        original_df["order_status"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
else:
    status_options = []

default_statuses = (
    ["fulfilled"]
    if "fulfilled" in status_options
    else status_options
)

selected_statuses = st.sidebar.multiselect(
    "Order Status",
    options=status_options,
    default=default_statuses,
    help=(
        "Fulfilled orders represent completed sales. "
        "Other statuses may represent orders that are not fully completed."
    ),
)


# Branches
branch_options = (
    sorted(original_df["branch_name"].dropna().unique().tolist())
    if "branch_name" in original_df.columns
    else []
)

selected_branches = st.sidebar.multiselect(
    "Branches",
    options=branch_options,
    default=branch_options,
)


# Categories
category_options = (
    sorted(original_df["category"].dropna().unique().tolist())
    if "category" in original_df.columns
    else []
)

selected_categories = st.sidebar.multiselect(
    "Product Categories",
    options=category_options,
    default=category_options,
)


# Brands
brand_options = (
    sorted(original_df["brand"].dropna().unique().tolist())
    if "brand" in original_df.columns
    else []
)

selected_brands = st.sidebar.multiselect(
    "Brands",
    options=brand_options,
    default=brand_options,
)


# --------------------------------------------------
# APPLY FILTERS
# --------------------------------------------------

df = original_df.copy()

df = df[
    (df["order_date"].dt.date >= start_date)
    & (df["order_date"].dt.date <= end_date)
]

if "order_status" in df.columns:
    df = df[
        df["order_status"].isin(selected_statuses)
    ]

if "branch_name" in df.columns:
    df = df[
        df["branch_name"].isin(selected_branches)
    ]

if "category" in df.columns:
    df = df[
        df["category"].isin(selected_categories)
    ]

if "brand" in df.columns:
    df = df[
        df["brand"].isin(selected_brands)
    ]


st.sidebar.divider()

st.sidebar.caption(
    f"Order-item rows after filters: {len(df):,}"
)


if df.empty:
    show_empty_message()
    st.stop()


# --------------------------------------------------
# OVERALL PERFORMANCE INDICATORS
# --------------------------------------------------

st.divider()

st.header("Overall Sales Trend Indicators")

summary = calculate_sales_summary(df)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Unique Orders",
    format_number(summary["total_orders"]),
)

col2.metric(
    "Net Sales",
    f'{format_money(summary["total_revenue"])} IRR',
)

col3.metric(
    "Gross Profit",
    f'{format_money(summary["gross_profit"])} IRR',
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Units Sold",
    format_number(summary["units_sold"]),
)

col5.metric(
    "Unique Customers",
    format_number(summary["unique_customers"]),
)

col6.metric(
    "Average Order Value",
    f'{format_money(summary["average_order_value"])} IRR',
)


st.caption(
    "Net sales represent sales after discounts and before tax. "
    "Gross profit excludes operating expenses and uses historical "
    "unit-cost snapshots from the shared data loader."
)

st.info(
    "The default view includes fulfilled orders only. "
    "When other statuses are selected, the analysis may include "
    "orders that do not represent completed sales."
)


# --------------------------------------------------
# TREND FREQUENCY
# --------------------------------------------------

st.divider()

st.header("Sales Trends Over Time")

frequency = st.selectbox(
    "Trend Frequency",
    options=["Monthly", "Weekly", "Daily"],
    index=0,
)

if frequency == "Daily":
    trend_df = calculate_daily_trends(df)

    if not trend_df.empty:
        trend_df["period"] = (
            pd.to_datetime(trend_df["date"])
            .dt.strftime("%Y-%m-%d")
        )

elif frequency == "Weekly":
    trend_df = calculate_weekly_trends(df)

    if not trend_df.empty:
        trend_df["period"] = trend_df["year_week"]

else:
    trend_df = calculate_monthly_trends(
        df,
        start_date=start_date,
        end_date=end_date,
    )

    if not trend_df.empty:
        trend_df["period"] = trend_df["year_month"]


if not trend_df.empty:

    selected_metric = st.selectbox(
        "Primary Trend Metric",
        options=[
            "Net Sales",
            "Gross Profit",
            "Units Sold",
            "Unique Orders",
            "Unique Customers",
            "Average Order Value",
        ],
    )

    metric_mapping = {
        "Net Sales": "total_revenue",
        "Gross Profit": "gross_profit",
        "Units Sold": "units_sold",
        "Unique Orders": "total_orders",
        "Unique Customers": "unique_customers",
        "Average Order Value": "average_order_value",
    }

    metric_column = metric_mapping[selected_metric]

    metric_chart(
        trend_df,
        x="period",
        y=metric_column,
        title=f"{selected_metric} - {frequency} Trend",
        y_label=selected_metric,
    )

    if frequency == "Monthly":
        st.subheader("1. Monthly Growth Rates (MoM)")

        growth_columns = [
            "revenue_growth_pct",
            "orders_growth_pct",
            "units_growth_pct",
            "same_period_revenue_growth_pct",
            "same_period_orders_growth_pct",
            "same_period_units_growth_pct",
            "period_status",
        ]

        if all(column in trend_df.columns for column in growth_columns):
            # Report 1: Month-over-month growth for every complete,
            # consecutive calendar month. The first month has no comparator.
            mom_display = trend_df[
                [
                    "year_month",
                    "period_status",
                    "revenue_growth_pct",
                    "orders_growth_pct",
                    "units_growth_pct",
                ]
            ].copy()

            mom_display = mom_display.rename(
                columns={
                    "year_month": "Month",
                    "period_status": "Period Status",
                    "revenue_growth_pct": "Net Sales MoM Growth (%)",
                    "orders_growth_pct": "Orders MoM Growth (%)",
                    "units_growth_pct": "Units MoM Growth (%)",
                }
            )

            mom_format = {
                column: "{:.2f}%"
                for column in [
                    "Net Sales MoM Growth (%)",
                    "Orders MoM Growth (%)",
                    "Units MoM Growth (%)",
                ]
            }

            st.caption(
                "This table includes every month in the selected date range. "
                "Growth is calculated only when the current and previous "
                "calendar months are both complete and consecutive. "
                "The first month, and any month without a valid comparator, "
                "is shown as N/A."
            )
            st.dataframe(
                mom_display.style.format(mom_format, na_rep="N/A"),
                use_container_width=True,
                hide_index=True,
                height=800,
            )

            # Report 2: Same-period comparison is intentionally limited
            # to the final incomplete month.
            st.subheader("2. Same-Period Growth")
            same_period_columns = [
                "same_period_revenue_growth_pct",
                "same_period_orders_growth_pct",
                "same_period_units_growth_pct",
            ]
            same_period_mask = trend_df[same_period_columns].notna().any(axis=1)
            same_period_display = trend_df.loc[
                same_period_mask,
                [
                    "year_month",
                    "period_status",
                    *same_period_columns,
                ],
            ].copy()

            if same_period_display.empty:
                st.info(
                    "No incomplete final month is available for a "
                    "same-period comparison in the selected date range."
                )
            else:
                same_period_display = same_period_display.rename(
                    columns={
                        "year_month": "Month",
                        "period_status": "Period Status",
                        "same_period_revenue_growth_pct":
                            "Net Sales Same-Period Growth (%)",
                        "same_period_orders_growth_pct":
                            "Orders Same-Period Growth (%)",
                        "same_period_units_growth_pct":
                            "Units Same-Period Growth (%)",
                    }
                )
                same_period_format = {
                    column: "{:.2f}%"
                    for column in [
                        "Net Sales Same-Period Growth (%)",
                        "Orders Same-Period Growth (%)",
                        "Units Same-Period Growth (%)",
                    ]
                }
                st.caption(
                    "This report compares the available days in the final "
                    "partial month with the same day range in the previous month."
                )
                st.dataframe(
                    same_period_display.style.format(
                        same_period_format,
                        na_rep="N/A",
                    ),
                    use_container_width=True,
                    hide_index=True,
                    height=160,
                )

    with st.expander("View Detailed Time Trend Data", expanded=True):
        # The performance table contains every period and all core metrics.
        if frequency == "Monthly":
            detail_columns = [
                "year_month",
                "period_status",
                "total_orders",
                "total_revenue",
                "gross_profit",
                "units_sold",
                "unique_customers",
                "average_order_value",
            ]
        elif frequency == "Weekly":
            detail_columns = [
                "year_week",
                "total_orders",
                "total_revenue",
                "gross_profit",
                "units_sold",
                "unique_customers",
                "average_order_value",
            ]
        else:
            detail_columns = [
                "date",
                "total_orders",
                "total_revenue",
                "gross_profit",
                "units_sold",
                "unique_customers",
                "average_order_value",
            ]

        available_detail_columns = [
            column for column in detail_columns if column in trend_df.columns
        ]
        detail_display = trend_df[available_detail_columns].copy()
        detail_display = detail_display.rename(
            columns={
                "date": "Date",
                "year_week": "Week",
                "year_month": "Month",
                "period_status": "Period Status",
                "total_orders": "Orders",
                "total_revenue": "Net Sales (IRR)",
                "gross_profit": "Gross Profit (IRR)",
                "units_sold": "Units Sold",
                "unique_customers": "Unique Customers",
                "average_order_value": "Average Order Value (IRR)",
            }
        )

        detail_format = {
            column: "{:,.0f}"
            for column in [
                "Orders",
                "Units Sold",
                "Unique Customers",
                "Net Sales (IRR)",
                "Gross Profit (IRR)",
                "Average Order Value (IRR)",
            ]
            if column in detail_display.columns
        }

        st.caption(
            f"All {len(detail_display):,} periods are included in this table. "
            "Use the table's vertical scrollbar if the selected date range "
            "contains more rows than fit on screen."
        )
        st.dataframe(
            detail_display.style.format(detail_format, na_rep="N/A"),
            use_container_width=True,
            hide_index=True,
            height=800,
        )


# --------------------------------------------------
# REVENUE AND PROFIT TREND
# --------------------------------------------------

st.divider()

st.header("Revenue and Profit Trend")

monthly_df = calculate_monthly_trends(
    df,
    start_date=start_date,
    end_date=end_date,
)

if not monthly_df.empty:

    financial_trend = monthly_df[
        [
            "year_month",
            "total_revenue",
            "gross_profit",
        ]
    ].copy()

    financial_trend = financial_trend.rename(
        columns={
            "year_month": "Month",
            "total_revenue": "Net Sales",
            "gross_profit": "Gross Profit",
        }
    )

    financial_long = financial_trend.melt(
        id_vars="Month",
        var_name="Metric",
        value_name="Amount",
    )

    fig = px.line(
        financial_long,
        x="Month",
        y="Amount",
        color="Metric",
        markers=True,
        title="Monthly Net Sales and Gross Profit",
    )

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Amount (IRR)",
        hovermode="x unified",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# --------------------------------------------------
# CATEGORY TRENDS
# --------------------------------------------------

st.divider()

st.header("Category Sales Trends")

category_df = calculate_category_trends(df)

if not category_df.empty:

    category_selection = st.multiselect(
        "Select Categories to Compare",
        options=sorted(
            category_df["category"].dropna().unique().tolist()
        ),
        default=sorted(
            category_df["category"].dropna().unique().tolist()
        ),
        key="category_trend_selection",
    )

    category_filtered = category_df[
        category_df["category"].isin(category_selection)
    ].copy()

    if not category_filtered.empty:

        fig = px.line(
            category_filtered,
            x="year_month",
            y="total_revenue",
            color="category",
            markers=True,
            title="Monthly Net Sales by Category",
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Net Sales (IRR)",
            legend_title="Category",
            hovermode="x unified",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    with st.expander("Category Trend Data"):
        st.dataframe(
            category_df,
            use_container_width=True,
            hide_index=True,
        )


# --------------------------------------------------
# BRAND TRENDS
# --------------------------------------------------

st.divider()

st.header("Brand Sales Trends")

brand_df = calculate_brand_trends(df)

if not brand_df.empty:

    brand_selection = st.multiselect(
        "Select Brands to Compare",
        options=sorted(
            brand_df["brand"].dropna().unique().tolist()
        ),
        default=sorted(
            brand_df["brand"].dropna().unique().tolist()
        ),
        key="brand_trend_selection",
    )

    brand_filtered = brand_df[
        brand_df["brand"].isin(brand_selection)
    ].copy()

    if not brand_filtered.empty:

        fig = px.line(
            brand_filtered,
            x="year_month",
            y="total_revenue",
            color="brand",
            markers=True,
            title="Monthly Net Sales by Brand",
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Net Sales (IRR)",
            legend_title="Brand",
            hovermode="x unified",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    with st.expander("Brand Trend Data"):
        st.dataframe(
            brand_df,
            use_container_width=True,
            hide_index=True,
        )


# --------------------------------------------------
# BRANCH TRENDS
# --------------------------------------------------

st.divider()

st.header("Branch Sales Trends")

branch_df = calculate_branch_trends(df)

if not branch_df.empty:

    fig = px.line(
        branch_df,
        x="year_month",
        y="total_revenue",
        color="branch_name",
        markers=True,
        title="Monthly Net Sales by Branch",
    )

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Net Sales (IRR)",
        legend_title="Branch",
        hovermode="x unified",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    with st.expander("Branch Trend Data"):
        st.dataframe(
            branch_df,
            use_container_width=True,
            hide_index=True,
        )


# --------------------------------------------------
# SALES CHANNEL TRENDS
# --------------------------------------------------

if "sales_channel" in df.columns:

    channel_df = calculate_channel_trends(df)

    if not channel_df.empty:

        st.divider()

        st.header("Sales Channel Trends")

        fig = px.line(
            channel_df,
            x="year_month",
            y="total_revenue",
            color="sales_channel",
            markers=True,
            title="Monthly Net Sales by Channel",
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Net Sales (IRR)",
            legend_title="Sales Channel",
            hovermode="x unified",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        with st.expander("Sales Channel Trend Data"):
            st.dataframe(
                channel_df,
                use_container_width=True,
                hide_index=True,
            )


# --------------------------------------------------
# EXPORT REPORTS
# --------------------------------------------------

st.divider()

st.header("Export Trend Reports")

if st.button(
    "Generate CSV Reports",
    type="primary",
):

    try:
        reports = export_trend_reports(df)

        st.success(
            f"{len(reports)} reports generated successfully."
        )

        for filename, report in reports.items():

            st.download_button(
                label=f"Download {filename}",
                data=report.to_csv(index=False).encode("utf-8-sig"),
                file_name=filename,
                mime="text/csv",
                key=f"download_{filename}",
            )

    except Exception as exc:
        st.error(f"Report generation failed: {exc}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "QORVEX | Sales Trend Analysis | "
    "Retail Sales Intelligence"
)
