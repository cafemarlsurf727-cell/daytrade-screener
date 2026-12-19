import unittest
from datetime import date
from unittest.mock import patch

import daytrade_screener as ds


class MarketBreadthTests(unittest.TestCase):
    day = date(2026, 12, 17)
    html = """<p>2026年12月17日（木）の東証全体は、値上がり2,369銘柄。</p>
    <p>25日騰落レシオ（東証全体の値上がり・値下がり銘柄数ベース）は<strong>94.7%</strong>です。</p>"""

    def test_valid_public_data(self):
        self.assertAlmostEqual(ds.parse_public_market_breadth(self.html, self.day), 94.7)

    def test_stale_data_rejected(self):
        with self.assertRaises(ValueError):
            ds.parse_public_market_breadth(self.html, date(2026, 12, 18))

    def test_wrong_market_rejected(self):
        with self.assertRaises(ValueError):
            ds.parse_public_market_breadth(self.html.replace("東証全体", "東証プライム"), self.day)

    def test_ambiguous_values_rejected(self):
        with self.assertRaises(ValueError):
            ds.parse_public_market_breadth(self.html + self.html, self.day)

    def test_auto_data_does_not_change_screening(self):
        with patch.object(ds, "fetch_public_market_breadth", return_value=130.0):
            b = ds.TechnicalEngine.compute_market_breadth({}, as_of=self.day)
        self.assertEqual(ds.market_breadth_label(b), "130.0%（買われすぎ）")
        self.assertFalse(ds.RiskEngine(1000000, 0.01).should_suppress_reverse_buy(b))
        self.assertTrue(ds.RiskEngine(1000000, 0.01).should_suppress_reverse_buy({"ad_ratio": 130.0}))
        self.assertIn("130.0%（買われすぎ）", ds.Notifier.format_short_message(
            [], b, as_of_date=self.day, signal_date=date(2026, 12, 18)))

    def test_fetch_failure_is_not_fabricated(self):
        with patch.object(ds, "fetch_public_market_breadth", side_effect=ValueError("stale")):
            b = ds.TechnicalEngine.compute_market_breadth({}, as_of=self.day)
        self.assertIsNone(b["ad_ratio"])
        self.assertEqual(ds.market_breadth_label(b), "未取得・判定不可")

    def test_threshold_boundaries(self):
        self.assertEqual(ds.market_breadth_label({"ad_ratio": 125}), "125.0%（買われすぎ）")
        self.assertEqual(ds.market_breadth_label({"ad_ratio": 70}), "70.0%（通常圏）")
        self.assertEqual(ds.market_breadth_label({"ad_ratio": 69}), "69.0%（売られすぎ）")
