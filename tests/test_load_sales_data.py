
"""Unit tests for the shared QORVEX sales data loader."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.load_sales_data import load_sales_data


class TestSalesDataLoader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_sales_data()

    def test_data_is_not_empty(self):
        self.assertFalse(self.df.empty)

    def test_required_columns_exist(self):
        required = {
            "order_id",
            "order_item_id",
            "product_id",
            "customer_id",
            "branch_id",
            "staff_id",
            "quantity",
            "estimated_sales",
            "order_date",
        }
        self.assertTrue(required.issubset(self.df.columns))

    def test_order_item_ids_are_unique(self):
        self.assertTrue(self.df["order_item_id"].is_unique)

    def test_orders_can_have_multiple_items(self):
        items_per_order = self.df.groupby("order_id").size()
        self.assertGreater(items_per_order.max(), 1)

    def test_quantities_are_positive(self):
        self.assertTrue((self.df["quantity"] > 0).all())

    def test_sales_values_are_non_negative(self):
        self.assertTrue((self.df["estimated_sales"] >= 0).all())

    def test_order_dates_are_available(self):
        self.assertTrue(self.df["order_date"].notna().all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
