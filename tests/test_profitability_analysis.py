
"""Unit tests for Program 02: Profitability Analysis."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROGRAM_DIR = ROOT / "programs" / "01-retail-sales-intelligence"

for path in (ROOT, PROGRAM_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from shared.load_sales_data import load_sales_data
from profitability_analysis import (
    calculate_profitability,
    summarize_profitability,
    group_profitability,
)


class TestProfitabilityAnalysis(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        raw = load_sales_data()
        cls.df = calculate_profitability(raw)

    def test_data_is_not_empty(self):
        self.assertFalse(self.df.empty)

    def test_order_item_grain_is_preserved(self):
        self.assertTrue(self.df["order_item_id"].is_unique)

    def test_gross_profit_calculation(self):
        expected = (
            self.df["estimated_sales"] - self.df["purchase_cost"]
        )
        difference = (
            self.df["gross_profit"] - expected
        ).abs()
        self.assertLess(difference.max(), 1e-8)

    def test_margin_calculation(self):
        valid = self.df["estimated_sales"] != 0

        expected = (
            self.df.loc[valid, "gross_profit"]
            / self.df.loc[valid, "estimated_sales"]
            * 100
        )

        actual = self.df.loc[valid, "gross_margin_pct"]

        self.assertTrue(
            (actual - expected).abs().max() < 1e-8
        )

    def test_order_count_uses_unique_orders(self):
        summary = summarize_profitability(self.df)

        self.assertEqual(
            summary["order_count"],
            self.df["order_id"].nunique()
        )

    def test_profitability_summary_reconciles(self):
        summary = summarize_profitability(self.df)

        expected_profit = (
            summary["net_sales"]
            - summary["cost_of_goods_sold"]
        )

        self.assertAlmostEqual(
            summary["gross_profit"],
            expected_profit,
            places=6
        )

    def test_category_groups_reconcile(self):
        grouped = group_profitability(
            self.df, ["category"]
        )

        self.assertAlmostEqual(
            grouped["net_sales"].sum(),
            self.df["estimated_sales"].sum(),
            places=6
        )

        self.assertAlmostEqual(
            grouped["gross_profit"].sum(),
            self.df["gross_profit"].sum(),
            places=6
        )

    def test_empty_data_summary(self):
        summary = summarize_profitability(
            self.df.iloc[0:0]
        )

        self.assertEqual(summary["order_count"], 0)
        self.assertEqual(summary["gross_profit"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
