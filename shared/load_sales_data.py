
import sqlite3
import pandas as pd
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "datasets" / "sales" / "sarayetel.db"


def load_sales_data():
    query = """
    SELECT
        o.order_id,
        o.customer_id,
        o.product_id,
        o.order_date,
        p.category,
        p.brand,
        p.model_name,
        p.price
    FROM orders AS o
    JOIN products AS p
        ON o.product_id = p.product_id
    """

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)

    df["order_date"] = pd.to_datetime(df["order_date"])
    df["estimated_sales"] = df["price"]

    return df


if __name__ == "__main__":
    sales_df = load_sales_data()

    print("Sales data loaded successfully!")
    print("Shape:", sales_df.shape)
    print("\nFirst 5 records:")
    print(sales_df.head())

    print("\nEstimated total sales:")
    print(f"{sales_df['estimated_sales'].sum():,.0f}")
