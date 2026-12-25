
from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = {
    "order_id",
    "order_item_id",
    "customer_id",
    "branch_id",
    "branch_name",
    "staff_id",
    "staff_name",
    "quantity",
    "estimated_sales",
    "purchase_cost",
    "gross_profit",
    "order_date",
}


def _validate_sales_data(df: pd.DataFrame) -> None:
    """Validate the order-item-level sales dataset."""
    missing = REQUIRED_COLUMNS.difference(df.columns)

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing))
        )

    if df["order_item_id"].duplicated().any():
        raise ValueError(
            "Duplicate order_item_id values detected. "
            "Sales data must contain one row per order item."
        )


def _prepare_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a safe copy of the input sales dataset."""
    if df.empty:
        return df.copy()

    _validate_sales_data(df)

    result = df.copy()

    numeric_columns = [
        "quantity",
        "estimated_sales",
        "purchase_cost",
        "gross_profit",
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        ).fillna(0)

    result["order_date"] = pd.to_datetime(
        result["order_date"],
        errors="coerce",
    )

    return result


def calculate_performance(
    df: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """
    Calculate branch or sales-staff performance.

    Input grain:
        One row per order item.

    Typical grouping:
        Branch:
            ["branch_id", "branch_name"]

        Sales staff:
            ["staff_id", "staff_name", "branch_id", "branch_name"]
    """
    if df.empty:
        return pd.DataFrame()

    data = _prepare_sales_data(df)

    allowed_dimensions = {
        "branch_id",
        "branch_name",
        "staff_id",
        "staff_name",
    }

    if not group_columns:
        raise ValueError("At least one grouping column is required.")

    invalid_dimensions = set(group_columns).difference(
        allowed_dimensions
    )

    if invalid_dimensions:
        raise ValueError(
            "Unsupported grouping columns: "
            + ", ".join(sorted(invalid_dimensions))
        )

    missing_dimensions = set(group_columns).difference(data.columns)

    if missing_dimensions:
        raise ValueError(
            "Missing grouping columns: "
            + ", ".join(sorted(missing_dimensions))
        )

    result = (
        data.groupby(
            group_columns,
            dropna=False,
            as_index=False,
        )
        .agg(
            total_orders=("order_id", "nunique"),
            order_item_rows=("order_item_id", "nunique"),
            units_sold=("quantity", "sum"),
            unique_customers=("customer_id", "nunique"),
            revenue=("estimated_sales", "sum"),
            total_cost=("purchase_cost", "sum"),
            gross_profit=("gross_profit", "sum"),
        )
    )

    result["gross_margin_pct"] = (
        result["gross_profit"]
        .div(result["revenue"].where(result["revenue"] != 0))
        .mul(100)
        .fillna(0)
    )

    total_revenue = result["revenue"].sum()
    total_profit = result["gross_profit"].sum()

    result["revenue_share_pct"] = (
        result["revenue"] / total_revenue * 100
        if total_revenue > 0
        else 0
    )

    result["profit_share_pct"] = (
        result["gross_profit"] / total_profit * 100
        if total_profit > 0
        else 0
    )

    result["average_order_value"] = (
        result["revenue"]
        .div(result["total_orders"].where(result["total_orders"] != 0))
        .fillna(0)
    )

    result["average_revenue_per_unit"] = (
        result["revenue"]
        .div(result["units_sold"].where(result["units_sold"] != 0))
        .fillna(0)
    )

    result = result.sort_values(
        "revenue",
        ascending=False,
    ).reset_index(drop=True)

    result["revenue_rank"] = (
        result["revenue"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    result["profit_rank"] = (
        result["gross_profit"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    return result


def summarize_performance(df: pd.DataFrame) -> dict:
    """Calculate overall branch and staff performance KPIs."""
    if df.empty:
        return {
            "total_branches": 0,
            "total_staff": 0,
            "total_orders": 0,
            "order_item_rows": 0,
            "units_sold": 0,
            "unique_customers": 0,
            "revenue": 0,
            "total_cost": 0,
            "gross_profit": 0,
            "gross_margin_pct": 0,
        }

    data = _prepare_sales_data(df)

    revenue = data["estimated_sales"].sum()
    cost = data["purchase_cost"].sum()
    profit = data["gross_profit"].sum()

    return {
        "total_branches": data["branch_id"].nunique(),
        "total_staff": data["staff_id"].nunique(),
        "total_orders": data["order_id"].nunique(),
        "order_item_rows": data["order_item_id"].nunique(),
        "units_sold": data["quantity"].sum(),
        "unique_customers": data["customer_id"].nunique(),
        "revenue": revenue,
        "total_cost": cost,
        "gross_profit": profit,
        "gross_margin_pct": (
            profit / revenue * 100
            if revenue > 0
            else 0
        ),
    }


def calculate_monthly_performance(
    df: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    """
    Calculate monthly performance by branch or sales staff.

    group_column:
        "branch_name" or "staff_name"
    """
    if df.empty:
        return pd.DataFrame()

    allowed_dimensions = {"branch_name", "staff_name"}

    if group_column not in allowed_dimensions:
        raise ValueError(
            "group_column must be 'branch_name' or 'staff_name'."
        )

    data = _prepare_sales_data(df)
    data = data.dropna(subset=["order_date"])

    if data.empty:
        return pd.DataFrame()

    data["month"] = data["order_date"].dt.to_period("M").astype(str)

    return (
        data.groupby(
            ["month", group_column],
            dropna=False,
            as_index=False,
        )
        .agg(
            total_orders=("order_id", "nunique"),
            units_sold=("quantity", "sum"),
            revenue=("estimated_sales", "sum"),
            gross_profit=("gross_profit", "sum"),
        )
        .sort_values(["month", group_column])
        .reset_index(drop=True)
    )


def calculate_branch_staff_matrix(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate performance for each staff member within each branch."""
    return calculate_performance(
        df,
        [
            "branch_id",
            "branch_name",
            "staff_id",
            "staff_name",
        ],
    )
