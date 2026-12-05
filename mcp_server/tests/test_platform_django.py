"""Database-backed parts (warehouse status, hoarding assessment). Needs Django + PostgreSQL:
run with  python manage.py test mcp_server  (skipped under plain unittest)."""
import tempfile
import unittest
from pathlib import Path

from django.conf import settings
from django.test import TestCase, override_settings

MODEL_DIR = tempfile.mkdtemp()


@unittest.skipUnless(settings.configured, "run through: python manage.py test mcp_server")
@override_settings(ML_MODEL_PATH=Path(MODEL_DIR) / "test_detector.joblib")
class PlatformDataTests(TestCase):
    def setUp(self):
        from core.models import CooperativeUnit, ResourceNodePlot, StakeholderUser, TelemetryReading
        from ml import service
        from ml.tests.helpers import simulator_readings

        service.reset_detector()
        owner = StakeholderUser.objects.create_user(username="farmer", password="Str0ng-Pass-2026",
                                                    wallet_address="0x" + "a" * 40)
        coop = CooperativeUnit.objects.create(name="Coop Sfax", governorate="Sfax")
        node = ResourceNodePlot.objects.create(coop=coop, owner=owner, node_code="SFX-WH-001",
                                               crop_or_sector_type="OLIVE_OIL")
        TelemetryReading.objects.bulk_create(
            TelemetryReading(node=node, timestamp=r["timestamp"], metric_type=r["metric_type"], value=r["value"])
            for r in simulator_readings(hoarding=True))

    def test_warehouse_status_has_features_and_no_personal_data(self):
        from mcp_server import platform_data
        status = platform_data.warehouse_status("SFX-WH-001")
        self.assertTrue(status["has_readings"])
        self.assertGreater(status["price_vs_14d_median_pct"], 25)
        self.assertGreater(status["days_of_cover"], 45)
        text = str(status)
        self.assertNotIn("farmer", text)
        self.assertNotIn("0xaaaa", text)

    def test_assess_hoarding_risk_is_critical_and_read_only(self):
        from core.models import AnomalyAndForecastEvent
        from mcp_server import platform_data
        verdict = platform_data.assess_hoarding_risk("SFX-WH-001")
        self.assertEqual((verdict["verdict"], verdict["severity"]), ("SPECULATIVE_HOARDING", "CRITICAL"))
        self.assertEqual(AnomalyAndForecastEvent.objects.count(), 0)

    def test_unknown_warehouse_lists_known_ones(self):
        from mcp_server import platform_data
        with self.assertRaisesRegex(ValueError, "SFX-WH-001"):
            platform_data.warehouse_status("NOPE")
