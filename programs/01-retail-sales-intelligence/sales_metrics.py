
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.load_sales_data import load_sales_data


def calculate_sales_metrics(df):

    metrics = {
        "total_orders": len(df),
        "unique_customers": df["customer_id"].nunique(),
        "unique_products_sold": df["product_id"].nunique(),
        "estimated_sales": df["estimated_sales"].sum(),
        "average_order_value": df["estimated_sales"].mean(),
    }

    return metrics


def main():
    df = load_sales_data()
    metrics = calculate_sales_metrics(df)

    print("\nSALES PERFORMANCE METRICS")
    print("=" * 45)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:,.2f}")
        else:
            print(f"{name}: {value:,}")


if __name__ == "__main__":
    main()
