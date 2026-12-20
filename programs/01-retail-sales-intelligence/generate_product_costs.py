
import sqlite3
import numpy as np
from pathlib import Path


DB_PATH = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "sales"
    / "sarayetel.db"
)

# Base purchase-cost ratios by category
CATEGORY_COST_RATIOS = {
    "Mobile": 0.88,
    "Laptop": 0.86,
    "Tablet": 0.87,
    "Gaming": 0.82,
    "Accessory": 0.70
}

# Reproducible random generator
rng = np.random.default_rng(42)


def main():

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS product_costs (
                product_id INTEGER PRIMARY KEY,
                purchase_cost REAL NOT NULL,
                cost_ratio REAL NOT NULL,
                FOREIGN KEY (product_id)
                    REFERENCES products(product_id)
            )
        """)

        cursor.execute("""
            SELECT product_id, category, price
            FROM products
        """)

        products = cursor.fetchall()

        inserted_count = 0

        for product_id, category, selling_price in products:

            if category not in CATEGORY_COST_RATIOS:
                raise ValueError(
                    f"Unknown category: {category}"
                )

            base_ratio = CATEGORY_COST_RATIOS[category]

            # Add small product-level variation
            cost_ratio = base_ratio + rng.uniform(-0.04, 0.04)

            # Ensure a positive gross margin
            cost_ratio = min(max(cost_ratio, 0.60), 0.95)

            purchase_cost = round(
                selling_price * cost_ratio,
                2
            )

            if purchase_cost >= selling_price:
                raise ValueError(
                    f"Invalid purchase cost for product {product_id}"
                )

            cursor.execute("""
                INSERT OR IGNORE INTO product_costs (
                    product_id,
                    purchase_cost,
                    cost_ratio
                )
                VALUES (?, ?, ?)
            """, (
                product_id,
                purchase_cost,
                cost_ratio
            ))

            inserted_count += cursor.rowcount

        conn.commit()

        cursor.execute("""
            SELECT COUNT(*)
            FROM product_costs
        """)

        total_records = cursor.fetchone()[0]

        cursor.execute("""
            SELECT
                MIN(p.price - pc.purchase_cost),
                MAX(p.price - pc.purchase_cost)
            FROM products p
            JOIN product_costs pc
                ON p.product_id = pc.product_id
        """)

        min_profit, max_profit = cursor.fetchone()

        print("Product costs generated successfully!")
        print("New records:", inserted_count)
        print("Total cost records:", total_records)
        print(f"Minimum gross profit: {min_profit:,.0f}")
        print(f"Maximum gross profit: {max_profit:,.0f}")


if __name__ == "__main__":
    main()
