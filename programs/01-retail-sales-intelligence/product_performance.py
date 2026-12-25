
import pandas as pd


REQUIRED_COLUMNS = {
    "order_id",
    "order_item_id",
    "customer_id",
    "product_id",
    "category",
    "brand",
    "model_name",
    "quantity",
    "estimated_sales",
    "purchase_cost",
    "gross_profit",
    "order_date",
}


def calculate_product_performance(sales_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate product-level performance metrics.

    Input grain:
        One row per order item.

    Output grain:
        One row per product.
    """
    if sales_df.empty:
        return pd.DataFrame()

    missing_columns = REQUIRED_COLUMNS.difference(sales_df.columns)
    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    df = sales_df.copy()

    numeric_columns = [
        "quantity",
        "estimated_sales",
        "purchase_cost",
        "gross_profit",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    grouped = (
        df.groupby(
            ["product_id", "category", "brand", "model_name"],
            dropna=False,
            as_index=False,
        )
        .agg(
            total_orders=("order_id", "nunique"),
            order_item_count=("order_item_id", "nunique"),
            unique_customers=("customer_id", "nunique"),
            units_sold=("quantity", "sum"),
            total_revenue=("estimated_sales", "sum"),
            total_cost=("purchase_cost", "sum"),
            total_gross_profit=("gross_profit", "sum"),
        )
    )

    grouped["gross_margin_pct"] = (
        grouped["total_gross_profit"]
        .div(grouped["total_revenue"].where(grouped["total_revenue"] != 0))
        .mul(100)
        .fillna(0)
    )

    grouped["average_selling_price"] = (
        grouped["total_revenue"]
        .div(grouped["units_sold"].where(grouped["units_sold"] != 0))
        .fillna(0)
    )

    total_revenue = grouped["total_revenue"].sum()
    total_profit = grouped["total_gross_profit"].sum()
    total_units = grouped["units_sold"].sum()

    grouped["revenue_share_pct"] = (
        grouped["total_revenue"] / total_revenue * 100
        if total_revenue > 0
        else 0
    )

    grouped["profit_share_pct"] = (
        grouped["total_gross_profit"] / total_profit * 100
        if total_profit > 0
        else 0
    )

    grouped["units_share_pct"] = (
        grouped["units_sold"] / total_units * 100
        if total_units > 0
        else 0
    )

    rank_metrics = {
        "revenue_rank": "total_revenue",
        "units_sold_rank": "units_sold",
        "gross_profit_rank": "total_gross_profit",
        "gross_margin_rank": "gross_margin_pct",
    }

    for rank_column, metric_column in rank_metrics.items():
        grouped[rank_column] = (
            grouped[metric_column]
            .rank(method="min", ascending=False)
            .astype(int)
        )

    return grouped.sort_values(
        "total_revenue",
        ascending=False,
    ).reset_index(drop=True)


def summarize_product_performance(
    product_df: pd.DataFrame,
) -> dict:
    """Return overall product performance KPIs."""
    if product_df.empty:
        return {
            "total_products": 0,
            "total_orders": 0,
            "total_units_sold": 0,
            "total_revenue": 0,
            "total_cost": 0,
            "total_gross_profit": 0,
            "gross_margin_pct": 0,
            "average_revenue_per_product": 0,
        }

    total_revenue = product_df["total_revenue"].sum()
    total_cost = product_df["total_cost"].sum()
    total_profit = product_df["total_gross_profit"].sum()
    total_products = product_df["product_id"].nunique()

    return {
        "total_products": total_products,
        "total_orders": int(product_df["total_orders"].sum()),
        "total_units_sold": product_df["units_sold"].sum(),
        "total_revenue": total_revenue,
        "total_cost": total_cost,
        "total_gross_profit": total_profit,
        "gross_margin_pct": (
            total_profit / total_revenue * 100
            if total_revenue > 0
            else 0
        ),
        "average_revenue_per_product": (
            total_revenue / total_products
            if total_products > 0
            else 0
        ),
    }


def group_product_performance(
    sales_df: pd.DataFrame,
    dimensions: list[str],
) -> pd.DataFrame:
    """
    Aggregate product performance by one or more dimensions,
    such as category or brand.
    """
    if sales_df.empty:
        return pd.DataFrame()

    allowed_dimensions = {
        "category",
        "brand",
        "branch_name",
        "sales_channel_name",
    }

    invalid_dimensions = set(dimensions).difference(allowed_dimensions)
    if invalid_dimensions:
        raise ValueError(
            "Unsupported dimensions: "
            + ", ".join(sorted(invalid_dimensions))
        )

    missing_columns = set(dimensions).difference(sales_df.columns)
    if missing_columns:
        raise ValueError(
            "Missing grouping columns: "
            + ", ".join(sorted(missing_columns))
        )

    required = {
        "order_id",
        "order_item_id",
        "customer_id",
        "quantity",
        "estimated_sales",
        "purchase_cost",
        "gross_profit",
    }
    missing_columns = required.difference(sales_df.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    result = (
        sales_df.groupby(
            dimensions,
            dropna=False,
            as_index=False,
        )
        .agg(
            total_products=("product_id", "nunique"),
            total_orders=("order_id", "nunique"),
            order_item_count=("order_item_id", "nunique"),
            unique_customers=("customer_id", "nunique"),
            units_sold=("quantity", "sum"),
            total_revenue=("estimated_sales", "sum"),
            total_cost=("purchase_cost", "sum"),
            total_gross_profit=("gross_profit", "sum"),
        )
    )

    result["gross_margin_pct"] = (
        result["total_gross_profit"]
        .div(result["total_revenue"].where(result["total_revenue"] != 0))
        .mul(100)
        .fillna(0)
    )

    return result.sort_values(
        "total_revenue",
        ascending=False,
    ).reset_index(drop=True)


def calculate_monthly_product_trend(
    sales_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate monthly product sales and profit trends."""
    if sales_df.empty:
        return pd.DataFrame()

    required = {
        "order_date",
        "quantity",
        "estimated_sales",
        "gross_profit",
    }
    missing_columns = required.difference(sales_df.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    df = sales_df.copy()
    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="coerce",
    )
    df = df.dropna(subset=["order_date"])

    if df.empty:
        return pd.DataFrame()

    df["month"] = df["order_date"].dt.to_period("M").astype(str)

    return (
        df.groupby("month", as_index=False)
        .agg(
            units_sold=("quantity", "sum"),
            total_revenue=("estimated_sales", "sum"),
            total_gross_profit=("gross_profit", "sum"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
