"""The database path of TelemetryAnomalySkill (node_code only). Needs Django + PostgreSQL:
run with  python manage.py test skills  (skipped under plain unittest)."""
import tempfile
import unittest
from pathlib import Path

from django.conf import settings
from django.test import TestCase, override_settings

MODEL_DIR = tempfile.mkdtemp()


@unittest.skipUnless(settings.configured, "run through: python manage.py test skills")
@override_settings(ML_MODEL_PATH=Path(MODEL_DIR) / "test_detector.joblib")
class SkillWithDatabaseTests(TestCase):
    def setUp(self):
        from core.models import CooperativeUnit, ResourceNodePlot, StakeholderUser, TelemetryReading
        from ml import service
        from ml.tests.helpers import simulator_readings

        service.reset_detector()
        owner = StakeholderUser.objects.create_user(username="farmer", password="Str0ng-Pass-2026")
        coop = CooperativeUnit.objects.create(name="Coop Sfax", governorate="Sfax")
        node = ResourceNodePlot.objects.create(coop=coop, owner=owner, node_code="SFX-WH-001",
                                               crop_or_sector_type="OLIVE_OIL")
        TelemetryReading.objects.bulk_create(
            TelemetryReading(node=node, timestamp=r["timestamp"], metric_type=r["metric_type"], value=r["value"])
            for r in simulator_readings(hoarding=True))

    def test_loads_the_warehouse_from_the_database(self):
        from skills import TelemetryAnomalySkill
        out = TelemetryAnomalySkill().run({"node_code": "SFX-WH-001"}).output
        self.assertEqual((out["verdict"], out["source"]), ("SPECULATIVE_HOARDING", "database"))

    def test_unknown_warehouse_is_a_clean_error(self):
        from skills import TelemetryAnomalySkill
        result = TelemetryAnomalySkill().run({"node_code": "NOPE"})
        self.assertFalse(result.ok)
        self.assertIn("Unknown warehouse", result.error)
