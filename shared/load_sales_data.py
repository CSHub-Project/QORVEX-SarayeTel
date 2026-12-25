"""Shared sales-data loader for QORVEX-SarayeTel.

Reads order-line grain data from the current SQLite schema. Monetary columns
are returned in major currency units, while the original minor-unit values are
also retained for exact calculations. No records are inserted or modified.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional, Union

import pandas as pd


# This file lives in <project_root>/shared/. Keep the database in the
# repository's established datasets/sales location.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "datasets" / "sales" / "sarayetel.db"


def load_sales_data(
    db_path: Optional[Union[str, Path]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    order_statuses: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Load one row per order item.

    Args:
        db_path: Optional alternate SQLite path (useful for tests).
        start_date: Inclusive ISO date/datetime filter on orders.ordered_at.
        end_date: Inclusive ISO date/datetime filter on orders.ordered_at.
        order_statuses: Optional list of order status codes to include.

    Returns:
        DataFrame at order-item grain. ``estimated_sales`` is line sales after
        line discount and before tax, in major currency units. ``purchase_cost``
        is extended cost at sale, in major currency units.
    """
    database = Path(db_path) if db_path is not None else DB_PATH
    if not database.exists():
        raise FileNotFoundError(
            f"QORVEX database not found: {database}. "
            "Place sarayetel.db in datasets/sales/ or pass db_path explicitly."
        )

    query = """
        SELECT
            o.order_id,
            o.order_number,
            oi.order_item_id,
            oi.line_number,
            o.customer_id,
            o.branch_id,
            b.branch_code,
            b.branch_name,
            o.primary_sales_employee_id AS staff_id,
            CASE
                WHEN e.employee_id IS NULL THEN NULL
                ELSE TRIM(COALESCE(e.first_name, '') || ' ' || COALESCE(e.last_name, ''))
            END AS staff_name,
            o.sales_channel_id,
            sc.channel_code AS sales_channel,
            sc.channel_name AS sales_channel_name,
            o.order_status_code AS order_status,
            o.ordered_at AS order_date,
            o.currency_code,
            cur.minor_unit,
            oi.product_id,
            p.sku,
            p.product_name AS model_name,
            COALESCE(pc.category_name, 'Uncategorized') AS category,
            COALESCE(br.brand_name, 'Unbranded') AS brand,
            oi.quantity_milli,
            oi.unit_sale_price_minor,
            oi.discount_minor,
            oi.tax_minor,
            oi.unit_cost_minor_at_sale,
            (oi.quantity_milli / 1000.0) AS quantity
        FROM order_items AS oi
        INNER JOIN orders AS o
            ON o.order_id = oi.order_id
        INNER JOIN products AS p
            ON p.product_id = oi.product_id
        LEFT JOIN product_categories AS pc
            ON pc.product_category_id = p.product_category_id
        LEFT JOIN brands AS br
            ON br.brand_id = p.brand_id
        LEFT JOIN branches AS b
            ON b.branch_id = o.branch_id
        LEFT JOIN employees AS e
            ON e.employee_id = o.primary_sales_employee_id
        LEFT JOIN sales_channels AS sc
            ON sc.sales_channel_id = o.sales_channel_id
        INNER JOIN currencies AS cur
            ON cur.currency_code = o.currency_code
        WHERE 1 = 1
    """
    params: list[object] = []

    if start_date:
        query += " AND date(o.ordered_at) >= date(?)"
        params.append(start_date)
    if end_date:
        query += " AND date(o.ordered_at) <= date(?)"
        params.append(end_date)
    if order_statuses:
        placeholders = ",".join("?" for _ in order_statuses)
        query += f" AND o.order_status_code IN ({placeholders})"
        params.extend(order_statuses)

    query += " ORDER BY o.ordered_at, o.order_id, oi.line_number"

    with sqlite3.connect(database) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    if df.empty:
        # Preserve datetime dtype for downstream filters and charts.
        df["order_date"] = pd.to_datetime(df.get("order_date"), errors="coerce")
        return df

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    # Convert integer minor units to major currency units in Python. This is
    # portable across SQLite versions (SQLite has no built-in exponentiation
    # operator) and retains the original integer columns for exact arithmetic.
    scale = 10.0 ** df["minor_unit"].astype(float)
    df["price"] = df["unit_sale_price_minor"] / scale
    df["unit_purchase_cost"] = df["unit_cost_minor_at_sale"] / scale
    df["gross_sales"] = (
        df["unit_sale_price_minor"] * df["quantity_milli"] / 1000.0 / scale
    )
    df["discount_amount"] = df["discount_minor"] / scale
    df["tax_amount"] = df["tax_minor"] / scale
    df["estimated_sales"] = df["gross_sales"] - df["discount_amount"]
    df["purchase_cost"] = (
        df["unit_cost_minor_at_sale"] * df["quantity_milli"] / 1000.0 / scale
    )
    df["gross_profit"] = df["estimated_sales"] - df["purchase_cost"]

    # Keep a familiar field name for older program code while also exposing
    # the explicit employee_id alias for newer code.
    df["employee_id"] = df["staff_id"]

    return df


if __name__ == "__main__":
    sales_df = load_sales_data()
    print("Sales data loaded successfully!")
    print("Database:", DB_PATH)
    print("Shape:", sales_df.shape)
    print("Unique orders:", sales_df["order_id"].nunique())
    print("Order lines:", len(sales_df))
    print("Currencies:", ", ".join(sorted(sales_df["currency_code"].dropna().unique())))
    print("\nFirst 5 records:")
    print(sales_df.head().to_string(index=False))
    print("\nSales by currency (after line discounts, before tax):")
    print(sales_df.groupby("currency_code")["estimated_sales"].sum().to_string())
