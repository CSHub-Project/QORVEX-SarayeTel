
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


def main():
    # Load sales data
    df = load_sales_data()

    # Create output directory
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)

    # 1. Sales by category
    category_sales = (
        df.groupby("category")["estimated_sales"]
        .sum()
        .sort_values()
    )

    plt.figure(figsize=(10, 6))
    category_sales.plot(kind="barh")
    plt.title("Estimated Sales by Product Category")
    plt.xlabel("Estimated Sales")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(output_dir / "sales_by_category.png", dpi=150)
    plt.close()

    # 2. Sales by brand
    brand_sales = (
        df.groupby("brand")["estimated_sales"]
        .sum()
        .sort_values()
    )

    plt.figure(figsize=(10, 7))
    brand_sales.plot(kind="barh")
    plt.title("Estimated Sales by Brand")
    plt.xlabel("Estimated Sales")
    plt.ylabel("Brand")
    plt.tight_layout()
    plt.savefig(output_dir / "sales_by_brand.png", dpi=150)
    plt.close()

    # 3. Top 10 products
    top_products = (
        df.groupby(["product_id", "brand", "model_name"])["estimated_sales"]
        .sum()
        .nlargest(10)
    )

    product_labels = [
        f"{brand} - {model}"
        for product_id, brand, model in top_products.index
    ]

    plt.figure(figsize=(12, 7))
    plt.barh(product_labels[::-1], top_products.values[::-1])
    plt.title("Top 10 Products by Estimated Sales")
    plt.xlabel("Estimated Sales")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(output_dir / "top_10_products.png", dpi=150)
    plt.close()

    print("Visualizations created successfully!")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
