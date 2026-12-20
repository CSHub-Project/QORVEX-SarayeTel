
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


def main():
    df = load_sales_data()

    # Sales by category
    category_sales = (
        df.groupby("category")
        .agg(
            total_orders=("order_id", "count"),
            estimated_sales=("estimated_sales", "sum")
        )
        .sort_values("estimated_sales", ascending=False)
    )

    # Sales by brand
    brand_sales = (
        df.groupby("brand")
        .agg(
            total_orders=("order_id", "count"),
            estimated_sales=("estimated_sales", "sum")
        )
        .sort_values("estimated_sales", ascending=False)
    )

    # Top 10 products
    top_products = (
        df.groupby(["product_id", "brand", "model_name"])
        .agg(
            total_orders=("order_id", "count"),
            estimated_sales=("estimated_sales", "sum")
        )
        .sort_values("estimated_sales", ascending=False)
        .head(10)
    )

    print("\nSALES BY CATEGORY")
    print(category_sales.to_string())

    print("\nSALES BY BRAND")
    print(brand_sales.to_string())

    print("\nTOP 10 PRODUCTS")
    print(top_products.to_string())


if __name__ == "__main__":
    main()
