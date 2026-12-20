
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


def main():

    df = load_sales_data()

    # 1. Overall product performance
    product_performance = (
        df.groupby(
            ["product_id", "category", "brand", "model_name"]
        )
        .agg(
            total_orders=("order_id", "count"),
            unique_customers=("customer_id", "nunique"),
            total_sales=("estimated_sales", "sum"),
            average_selling_price=("price", "mean")
        )
        .reset_index()
    )

    # 2. Calculate sales contribution
    total_sales = product_performance["total_sales"].sum()

    product_performance["sales_share"] = (
        product_performance["total_sales"]
        / total_sales * 100
    )

    # 3. Rank products by sales volume
    product_performance["sales_volume_rank"] = (
        product_performance["total_orders"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    # 4. Top 10 products by sales volume
    top_products = product_performance.nlargest(
        10, "total_orders"
    )

    # 5. Bottom 10 products by sales volume
    bottom_products = product_performance.nsmallest(
        10, "total_orders"
    )

    display_columns = [
        "product_id",
        "category",
        "brand",
        "model_name",
        "total_orders",
        "total_sales",
        "sales_share"
    ]

    # 6. Display top 10 products
    print("\nTOP 10 PRODUCTS BY SALES VOLUME")
    print("=" * 90)

    print(
        top_products[display_columns]
        .to_string(index=False, formatters={
            "total_sales": "{:,.0f}".format,
            "sales_share": "{:.2f}%".format
        })
    )

    # 7. Display bottom 10 products
    print("\nBOTTOM 10 PRODUCTS BY SALES VOLUME")
    print("=" * 90)

    print(
        bottom_products[display_columns]
        .to_string(index=False, formatters={
            "total_sales": "{:,.0f}".format,
            "sales_share": "{:.2f}%".format
        })
    )

    # 8. Product performance summary
    print("\nPRODUCT PERFORMANCE SUMMARY")
    print("=" * 60)

    print(f"Total products: {len(product_performance)}")
    print(f"Total orders: {product_performance['total_orders'].sum():,}")
    print(
        f"Average orders per product: "
        f"{product_performance['total_orders'].mean():.2f}"
    )

    # 9. Save complete analysis
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    product_performance.to_csv(
        output_dir / "product_performance.csv",
        index=False
    )

    print(f"\nFull report saved to: {output_dir}")

    # 10. Identify duplicate product names
    print("\nDUPLICATE PRODUCT NAMES")
    print("=" * 60)

    duplicates = (
        df.groupby(["brand", "model_name"])
        .agg(
            product_ids=("product_id", "nunique"),
            categories=("category", "nunique"),
            prices=("price", "nunique")
        )
        .query("product_ids > 1")
        .reset_index()
    )

    if duplicates.empty:
        print("No duplicate product names found.")
    else:
        print(duplicates.to_string(index=False))


if __name__ == "__main__":
    main()
