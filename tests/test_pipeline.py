"""Unit and integration tests for the food delivery analytics pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import analyze  # noqa: E402
import build_dashboard  # noqa: E402
import generate_data  # noqa: E402


class TestFoodDeliveryPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_raw = generate_data.generate_dataset(n_orders=1200, n_customers=300, seed=7)
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmpdir.name)
        cls.csv_path = cls.tmp_path / "orders.csv"
        cls.df_raw.to_csv(cls.csv_path, index=False)
        cls.df = analyze.load_and_enrich(cls.csv_path)
        cls.summary = analyze.build_summary(cls.df)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir.cleanup()

    def test_generated_data_integrity(self) -> None:
        self.assertEqual(len(self.df_raw), 1200)
        self.assertFalse(self.df_raw.isna().any().any())
        self.assertTrue(self.df_raw["customer_rating"].between(1, 5).all())
        self.assertTrue((self.df_raw["delivery_time_min"] > 0).all())
        self.assertTrue((self.df_raw["order_value"] > 0).all())

    def test_missing_required_columns_raises(self) -> None:
        bad_csv = self.tmp_path / "bad.csv"
        self.df_raw.drop(columns=["customer_rating"]).to_csv(bad_csv, index=False)
        with self.assertRaises(ValueError):
            analyze.load_and_enrich(bad_csv)

    def test_minimal_csv_defaults(self) -> None:
        minimal_csv = self.tmp_path / "minimal.csv"
        cols = list(analyze.REQUIRED_COLUMNS)
        self.df_raw[cols].head(50).to_csv(minimal_csv, index=False)
        enriched = analyze.load_and_enrich(minimal_csv)
        self.assertIn("delivery_delay_min", enriched.columns)
        self.assertIn("traffic_level", enriched.columns)
        self.assertEqual(len(enriched), 50)

    def test_summary_aggregations(self) -> None:
        ov = self.summary["overview"]
        self.assertEqual(ov["total_orders"], 1200)
        cat_share_sum = sum(c["order_share_pct"] for c in self.summary["categories"])
        self.assertAlmostEqual(cat_share_sum, 100.0, delta=0.2)

        loc_rev_sum = sum(l["revenue"] for l in self.summary["locations"])
        self.assertAlmostEqual(loc_rev_sum, ov["total_revenue"], delta=1.0)

        hour_orders = sum(h["orders"] for h in self.summary["hourly"]["by_hour"])
        self.assertEqual(hour_orders, 1200)

        seg_customers = sum(s["customers"] for s in self.summary["customer_frequency"]["segments"])
        self.assertEqual(seg_customers, ov["unique_customers"])

    def test_driver_models_directionality_and_fit(self) -> None:
        dt_m = self.summary["models"]["delivery_time_model"]
        self.assertGreater(dt_m["metrics"]["cv_r2"], 0.55)
        self.assertGreater(dt_m["coef_map"]["distance_km"], 1.0)
        self.assertGreater(dt_m["coef_map"]["traffic_level: Severe (vs Low)"], 5.0)

        sat_m = self.summary["models"]["satisfaction_model"]
        self.assertGreater(sat_m["metrics"]["cv_r2"], 0.35)
        self.assertLess(sat_m["coef_map"]["positive_delay_min"], -0.02)
        self.assertLess(sat_m["coef_map"]["order_issue"], -0.5)

    def test_dashboard_html_generation(self) -> None:
        html_path = self.tmp_path / "dashboard.html"
        build_dashboard.build_dashboard_html(self.df, self.summary, html_path)
        self.assertTrue(html_path.exists())
        content = html_path.read_text(encoding="utf-8")
        self.assertNotIn("__SUMMARY_JSON__", content)
        self.assertNotIn("__COMPACT_JSON__", content)
        self.assertIn("Food Delivery Time & Customer Behavior Analytics", content)

        # Verify summary JSON serialization works
        json_path = self.tmp_path / "summary.json"
        json_path.write_text(json.dumps(self.summary), encoding="utf-8")
        self.assertTrue(json_path.exists())


if __name__ == "__main__":
    unittest.main()
