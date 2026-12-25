
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROGRAM_DIR))

from shared.load_sales_data import load_sales_data

from branch_staff_performance import (
    calculate_performance,
    summarize_performance,
    calculate_monthly_performance,
    calculate_branch_staff_matrix,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="QORVEX | Branch & Staff Performance",
    page_icon="🏢",
    layout="wide",
)

st.title("Branch and Sales Staff Performance")
st.caption("QORVEX | SarayeTel - Retail Sales Intelligence")


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_performance_data():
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
    sales_df = load_performance_data()

except Exception as error:
    st.error(f"Could not load sales data: {error}")
    st.stop()


if sales_df.empty:
    st.warning("No sales data is available.")
    st.stop()


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

valid_dates = sales_df["order_date"].dropna()

if valid_dates.empty:
    st.error("No valid order dates were found.")
    st.stop()

min_date = valid_dates.min().date()
max_date = valid_dates.max().date()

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


# --------------------------------------------------
# ORDER STATUS FILTER
# --------------------------------------------------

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
        "Selecting other statuses may include orders that are "
        "not completed."
    ),
)

filtered_sales = filtered_sales[
    filtered_sales["order_status"].isin(selected_statuses)
]


# --------------------------------------------------
# BRANCH FILTER
# --------------------------------------------------

branch_options = (
    filtered_sales[["branch_id", "branch_name"]]
    .dropna(subset=["branch_id"])
    .drop_duplicates()
    .sort_values("branch_name")
)

branch_labels = {
    str(row.branch_id): row.branch_name
    for row in branch_options.itertuples(index=False)
}

selected_branch_ids = st.sidebar.multiselect(
    "Branches",
    options=list(branch_labels.keys()),
    default=list(branch_labels.keys()),
    format_func=lambda value: branch_labels[value],
)

filtered_sales = filtered_sales[
    filtered_sales["branch_id"].astype(str).isin(selected_branch_ids)
]


# --------------------------------------------------
# SALES STAFF FILTER
# --------------------------------------------------

staff_options = (
    filtered_sales[["staff_id", "staff_name", "branch_name"]]
    .dropna(subset=["staff_id"])
    .drop_duplicates()
    .sort_values(["staff_name", "branch_name"])
)

staff_labels = {
    str(row.staff_id): f"{row.staff_name} ({row.branch_name})"
    for row in staff_options.itertuples(index=False)
}

selected_staff_ids = st.sidebar.multiselect(
    "Sales Staff",
    options=list(staff_labels.keys()),
    default=list(staff_labels.keys()),
    format_func=lambda value: staff_labels[value],
)

filtered_sales = filtered_sales[
    filtered_sales["staff_id"].astype(str).isin(selected_staff_ids)
]


# --------------------------------------------------
# FILTER VALIDATION
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    f"Order-item rows after filters: {len(filtered_sales):,}"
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
            "Multiple currencies were found. "
            "Currency conversion is required before aggregating "
            "financial metrics."
        )
        st.stop()

    currency_code = currencies[0] if currencies else ""
else:
    currency_code = ""


def money(value):
    return f"{value:,.0f} {currency_code}".strip()


# --------------------------------------------------
# OVERALL PERFORMANCE
# --------------------------------------------------

try:
    summary = summarize_performance(filtered_sales)

    branch_df = calculate_performance(
        filtered_sales,
        ["branch_id", "branch_name"],
    )

    staff_df = calculate_performance(
        filtered_sales,
        ["staff_id", "staff_name"],
    )

    branch_staff_df = calculate_branch_staff_matrix(
        filtered_sales,
    )

except (ValueError, KeyError) as error:
    st.error(f"Could not calculate performance metrics: {error}")
    st.stop()


# --------------------------------------------------
# KEY PERFORMANCE INDICATORS
# --------------------------------------------------

st.divider()
st.subheader("Overall Performance Indicators")

kpi1, kpi2, kpi3 = st.columns(3)
kpi4, kpi5, kpi6 = st.columns(3)

kpi1.metric(
    "Branches Analyzed",
    f"{summary['total_branches']:,}",
)

kpi2.metric(
    "Sales Staff",
    f"{summary['total_staff']:,}",
)

kpi3.metric(
    "Unique Orders",
    f"{summary['total_orders']:,}",
)

kpi4.metric(
    "Units Sold",
    f"{summary['units_sold']:,.0f}",
)

kpi5.metric(
    "Net Sales",
    money(summary["revenue"]),
)

kpi6.metric(
    "Gross Profit",
    money(summary["gross_profit"]),
)

st.caption(
    f"Cost of goods sold: {money(summary['total_cost'])} | "
    f"Gross margin: {summary['gross_margin_pct']:.2f}% | "
    f"Order-item rows: {summary['order_item_rows']:,} | "
    f"Unique customers: {summary['unique_customers']:,}"
)

st.info(
    "Revenue represents sales after discounts and before tax. "
    "Gross profit uses historical unit-cost snapshots from the "
    "shared data loader and excludes operating expenses. "
    "The default view includes fulfilled orders only."
)


# --------------------------------------------------
# BRANCH PERFORMANCE
# --------------------------------------------------

st.divider()
st.subheader("Branch Performance")

if not branch_df.empty:

    branch_metric = st.selectbox(
        "Compare branches by",
        options=[
            "Revenue",
            "Gross Profit",
            "Units Sold",
            "Unique Orders",
            "Gross Margin",
        ],
        key="branch_metric",
    )

    branch_metric_columns = {
        "Revenue": ("revenue", "Net Sales"),
        "Gross Profit": ("gross_profit", "Gross Profit"),
        "Units Sold": ("units_sold", "Units Sold"),
        "Unique Orders": ("total_orders", "Unique Orders"),
        "Gross Margin": ("gross_margin_pct", "Gross Margin (%)"),
    }

    branch_column, branch_axis_label = branch_metric_columns[
        branch_metric
    ]

    branch_plot = branch_df.sort_values(
        branch_column,
        ascending=True,
    )

    fig_branch = px.bar(
        branch_plot,
        x=branch_column,
        y="branch_name",
        orientation="h",
        color="branch_name",
        hover_data=[
            "total_orders",
            "order_item_rows",
            "units_sold",
            "unique_customers",
            "revenue",
            "gross_profit",
            "gross_margin_pct",
            "revenue_share_pct",
        ],
        title=f"Branch Comparison by {branch_metric}",
    )

    fig_branch.update_layout(
        xaxis_title=branch_axis_label,
        yaxis_title="Branch",
        showlegend=False,
    )

    st.plotly_chart(
        fig_branch,
        use_container_width=True,
    )

    st.dataframe(
        branch_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "revenue": st.column_config.NumberColumn(
                "Net Sales",
                format="%,.0f",
            ),
            "total_cost": st.column_config.NumberColumn(
                "Cost of Goods Sold",
                format="%,.0f",
            ),
            "gross_profit": st.column_config.NumberColumn(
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
            "profit_share_pct": st.column_config.NumberColumn(
                "Profit Share",
                format="%.2f%%",
            ),
            "average_order_value": st.column_config.NumberColumn(
                "Average Order Value",
                format="%,.0f",
            ),
        },
    )


# --------------------------------------------------
# SALES STAFF PERFORMANCE
# --------------------------------------------------

st.divider()
st.subheader("Sales Staff Performance")

if not staff_df.empty:

    staff_metric = st.selectbox(
        "Rank sales staff by",
        options=[
            "Revenue",
            "Gross Profit",
            "Units Sold",
            "Unique Orders",
            "Gross Margin",
        ],
        key="staff_metric",
    )

    staff_metric_columns = {
        "Revenue": ("revenue", "Net Sales"),
        "Gross Profit": ("gross_profit", "Gross Profit"),
        "Units Sold": ("units_sold", "Units Sold"),
        "Unique Orders": ("total_orders", "Unique Orders"),
        "Gross Margin": ("gross_margin_pct", "Gross Margin (%)"),
    }

    staff_column, staff_axis_label = staff_metric_columns[
        staff_metric
    ]

    staff_plot = staff_df.nlargest(
        10,
        staff_column,
    ).sort_values(
        staff_column,
        ascending=True,
    )

    fig_staff = px.bar(
        staff_plot,
        x=staff_column,
        y="staff_name",
        orientation="h",
        color="staff_name",
        hover_data=[
            "total_orders",
            "order_item_rows",
            "units_sold",
            "unique_customers",
            "revenue",
            "gross_profit",
            "gross_margin_pct",
            "revenue_share_pct",
        ],
        title=f"Top 10 Sales Staff by {staff_metric}",
    )

    fig_staff.update_layout(
        xaxis_title=staff_axis_label,
        yaxis_title="Sales Staff",
        showlegend=False,
    )

    st.plotly_chart(
        fig_staff,
        use_container_width=True,
    )

    st.dataframe(
        staff_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "revenue": st.column_config.NumberColumn(
                "Net Sales",
                format="%,.0f",
            ),
            "total_cost": st.column_config.NumberColumn(
                "Cost of Goods Sold",
                format="%,.0f",
            ),
            "gross_profit": st.column_config.NumberColumn(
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
            "profit_share_pct": st.column_config.NumberColumn(
                "Profit Share",
                format="%.2f%%",
            ),
            "average_order_value": st.column_config.NumberColumn(
                "Average Order Value",
                format="%,.0f",
            ),
        },
    )


# --------------------------------------------------
# BRANCH AND STAFF COMPARISON
# --------------------------------------------------

st.divider()
st.subheader("Branch and Staff Performance Matrix")

if not branch_staff_df.empty:

    matrix_metric = st.selectbox(
        "Matrix metric",
        options=[
            "Revenue",
            "Gross Profit",
            "Units Sold",
            "Unique Orders",
        ],
        key="matrix_metric",
    )

    matrix_columns = {
        "Revenue": "revenue",
        "Gross Profit": "gross_profit",
        "Units Sold": "units_sold",
        "Unique Orders": "total_orders",
    }

    matrix_value = matrix_columns[matrix_metric]

    matrix_pivot = branch_staff_df.pivot_table(
        index="staff_name",
        columns="branch_name",
        values=matrix_value,
        aggfunc="sum",
        fill_value=0,
    )

    fig_matrix = px.imshow(
        matrix_pivot,
        text_auto=".2s",
        aspect="auto",
        color_continuous_scale="Blues",
        labels={
            "x": "Branch",
            "y": "Sales Staff",
            "color": matrix_metric,
        },
        title=f"{matrix_metric} by Branch and Sales Staff",
    )

    st.plotly_chart(
        fig_matrix,
        use_container_width=True,
    )

    st.dataframe(
        branch_staff_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "revenue": st.column_config.NumberColumn(
                "Net Sales",
                format="%,.0f",
            ),
            "gross_profit": st.column_config.NumberColumn(
                "Gross Profit",
                format="%,.0f",
            ),
            "gross_margin_pct": st.column_config.NumberColumn(
                "Gross Margin",
                format="%.2f%%",
            ),
        },
    )


# --------------------------------------------------
# MONTHLY BRANCH PERFORMANCE
# --------------------------------------------------

st.divider()
st.subheader("Monthly Branch Performance")

monthly_branch_df = calculate_monthly_performance(
    filtered_sales,
    "branch_name",
)

if not monthly_branch_df.empty:

    monthly_branch_metric = st.selectbox(
        "Monthly branch metric",
        options=[
            "Revenue",
            "Gross Profit",
            "Units Sold",
            "Unique Orders",
        ],
        key="monthly_branch_metric",
    )

    monthly_branch_columns = {
        "Revenue": "revenue",
        "Gross Profit": "gross_profit",
        "Units Sold": "units_sold",
        "Unique Orders": "total_orders",
    }

    monthly_branch_value = monthly_branch_columns[
        monthly_branch_metric
    ]

    fig_monthly_branch = px.line(
        monthly_branch_df,
        x="month",
        y=monthly_branch_value,
        color="branch_name",
        markers=True,
        title=f"Monthly Branch {monthly_branch_metric}",
    )

    fig_monthly_branch.update_layout(
        xaxis_title="Month",
        yaxis_title=monthly_branch_metric,
        legend_title="Branch",
    )

    st.plotly_chart(
        fig_monthly_branch,
        use_container_width=True,
    )


# --------------------------------------------------
# MONTHLY STAFF PERFORMANCE
# --------------------------------------------------

st.divider()
st.subheader("Monthly Sales Staff Performance")

monthly_staff_df = calculate_monthly_performance(
    filtered_sales,
    "staff_name",
)

if not monthly_staff_df.empty:

    top_staff_names = (
        staff_df.nlargest(10, "revenue")["staff_name"]
        .tolist()
    )

    monthly_staff_top = monthly_staff_df[
        monthly_staff_df["staff_name"].isin(top_staff_names)
    ]

    fig_monthly_staff = px.line(
        monthly_staff_top,
        x="month",
        y="revenue",
        color="staff_name",
        markers=True,
        title="Monthly Revenue - Top 10 Sales Staff",
    )

    fig_monthly_staff.update_layout(
        xaxis_title="Month",
        yaxis_title=f"Net Sales ({currency_code})",
        legend_title="Sales Staff",
    )

    st.plotly_chart(
        fig_monthly_staff,
        use_container_width=True,
    )


# --------------------------------------------------
# COMPLETE BRANCH PERFORMANCE TABLE
# --------------------------------------------------

st.divider()
st.subheader("Complete Branch Performance")

st.dataframe(
    branch_df,
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# COMPLETE STAFF PERFORMANCE TABLE
# --------------------------------------------------

st.divider()
st.subheader("Complete Sales Staff Performance")

st.dataframe(
    staff_df,
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "QORVEX | Branch and Sales Staff Performance Intelligence"
)
