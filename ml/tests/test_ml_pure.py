"""Unit tests of the pure ML code (no database). Run: python manage.py test ml"""
import unittest

import numpy as np
import pandas as pd

from ml.dataset import generate_dataset
from ml.detectors import HoardingDetector, IsolationForestDetector
from ml.evaluate import point_metrics
from ml.features import MAX_COVER_DAYS, build_features, readings_to_wide
from ml.forecast import forecast_price_change
from ml.training import train_detector
from ml.tests.helpers import simulator_readings


def hourly(node="N1", n=200, price=None, weight=None):
    rng = np.random.default_rng(0)
    ts = pd.date_range("2026-09-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({
        "node_code": node, "timestamp": ts,
        "WEIGHT": weight if weight is not None else 12000 - 15 * np.arange(n),
        "ACID": rng.normal(0.6, 0.05, n), "HUMIDITY": rng.normal(55, 1.5, n), "TEMP": 18.0,
        "PRICE": price if price is not None else 18 + rng.normal(0, 0.05, n),
    })


class DatasetTests(unittest.TestCase):
    def test_same_seed_same_data_and_all_types_present(self):
        a, b = generate_dataset(days=90, seed=7), generate_dataset(days=90, seed=7)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(set(a["anomaly_type"]),
                         {"", "HOARDING", "MARKET_SHOCK", "QUALITY_DRIFT", "SENSOR_GLITCH"})
        self.assertFalse(a.loc[a["anomaly_type"] == "MARKET_SHOCK", "is_anomaly"].any())  # hard negative


class FeatureTests(unittest.TestCase):
    def test_price_spike_gives_high_zscore_and_change(self):
        df = hourly()
        df.loc[199, "PRICE"] = 25.0
        f = build_features(df).iloc[-1]
        self.assertGreater(f["price_zscore"], 3)
        self.assertGreater(f["price_change_pct"], 0.25)

    def test_stock_that_stops_leaving_gives_huge_cover(self):
        weight = np.r_[12000 - 15 * np.arange(100), np.full(100, 12000 - 15 * 99)]
        f = build_features(hourly(weight=weight))
        self.assertLess(f["days_of_cover"].iloc[90], 45)          # normal: ~33 days
        self.assertEqual(f["days_of_cover"].iloc[-1], MAX_COVER_DAYS)

    def test_no_future_leak_current_point_not_in_its_baseline(self):
        df = hourly()
        before = build_features(df)["price_zscore"].iloc[150]
        df.loc[151:, "PRICE"] = 99.0                               # change the future only
        self.assertAlmostEqual(build_features(df)["price_zscore"].iloc[150], before)

    def test_long_readings_to_wide(self):
        wide = readings_to_wide(pd.DataFrame(simulator_readings()))
        self.assertEqual(len(wide), 50)
        self.assertTrue({"WEIGHT", "ACID", "HUMIDITY", "TEMP", "PRICE"} <= set(wide.columns))


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = train_detector()

    def detect_live(self, hoarding):
        long = pd.DataFrame(simulator_readings(hoarding=hoarding))
        long["timestamp"] = pd.to_datetime(long["timestamp"], utc=True)
        return self.detector.detect(build_features(readings_to_wide(long)))

    def test_live_hoarding_stream_is_critical(self):
        r = self.detect_live(hoarding=True)
        self.assertIn("SPECULATIVE_HOARDING", set(r.loc[r["severity"] == "CRITICAL", "anomaly_type"]))

    def test_live_normal_stream_raises_no_alert(self):
        self.assertFalse(self.detect_live(hoarding=False)["is_alert"].any())

    def test_single_glitch_is_filtered_by_persistence(self):
        df = hourly()
        df.loc[180, "PRICE"] = 54.0                                # one absurd value
        r = self.detector.detect(build_features(df))
        self.assertFalse(r["is_alert"].any())
        self.assertTrue(r["z_flag"].iloc[180])                     # z-score saw it, decision ignored it

    def test_training_is_deterministic(self):
        feats = build_features(hourly())
        a = HoardingDetector(iforest=IsolationForestDetector(random_state=1)).fit(feats).iforest.score(feats)
        b = HoardingDetector(iforest=IsolationForestDetector(random_state=1)).fit(feats).iforest.score(feats)
        pd.testing.assert_series_equal(a, b)


class MetricAndForecastTests(unittest.TestCase):
    def test_point_metrics_on_known_example(self):
        m = point_metrics(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (0.5, 0.5, 0.5))

    def test_forecast_follows_the_trend(self):
        idx = pd.date_range("2026-09-01", periods=24, freq="h", tz="UTC")
        self.assertGreater(forecast_price_change(pd.Series(np.linspace(18, 21, 24), index=idx)), 0.05)
        self.assertAlmostEqual(forecast_price_change(pd.Series(18.0, index=idx)), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
