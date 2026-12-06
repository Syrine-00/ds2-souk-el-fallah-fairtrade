"""Integration: readings in PostgreSQL -> signal -> detector -> AnomalyAndForecastEvent."""
import tempfile
from pathlib import Path

from django.test import TestCase, override_settings
from rest_framework.test import APITestCase

from core.models import AnomalyAndForecastEvent, CooperativeUnit, ResourceNodePlot, StakeholderUser, TelemetryReading
from core.signals import telemetry_batch_ingested
from ml import service
from ml.tests.helpers import simulator_readings

MODEL_DIR = tempfile.mkdtemp()


@override_settings(ML_MODEL_PATH=Path(MODEL_DIR) / "test_detector.joblib")
class DetectionPipelineTests(TestCase):
    def setUp(self):
        service.reset_detector()  # trained once into the temp folder, then cached
        owner = StakeholderUser.objects.create_user(username="farmer", password="Str0ng-Pass-2026")
        coop = CooperativeUnit.objects.create(name="Coop Sfax", governorate="Sfax")
        self.node = ResourceNodePlot.objects.create(coop=coop, owner=owner, node_code="SFX-WH-001",
                                                    crop_or_sector_type="OLIVE_OIL")

    def ingest(self, hoarding):
        rows = simulator_readings(hoarding=hoarding)
        TelemetryReading.objects.bulk_create(
            TelemetryReading(node=self.node, timestamp=r["timestamp"], metric_type=r["metric_type"],
                             value=r["value"]) for r in rows)
        responses = telemetry_batch_ingested.send(sender=self.__class__, node_codes=["SFX-WH-001"],
                                                  since=rows[0]["timestamp"])
        return [event for _, events in responses for event in events]

    def test_hoarding_stream_creates_one_critical_event_with_forecast(self):
        events = self.ingest(hoarding=True)
        self.assertEqual([(e.severity, e.anomaly_type) for e in events], [("CRITICAL", "SPECULATIVE_HOARDING")])
        self.assertGreater(events[0].isolation_forest_score, 0.5)
        self.assertGreater(events[0].forecasted_price_change, 0)

    def test_normal_stream_creates_nothing(self):
        self.assertEqual(self.ingest(hoarding=False), [])
        self.assertEqual(AnomalyAndForecastEvent.objects.count(), 0)

    def test_same_episode_is_not_stored_twice(self):
        self.ingest(hoarding=True)
        service.run_detection(self.node)  # second look at the same data
        self.assertEqual(AnomalyAndForecastEvent.objects.count(), 1)

    def test_hoarding_after_a_settlement_is_a_new_episode(self):
        self.ingest(hoarding=True)
        self.node.is_dispatch_active = True  # what the agent sets once the settlement is anchored
        self.node.save()
        events = service.run_detection(self.node)
        self.assertEqual([e.anomaly_type for e in events], ["SPECULATIVE_HOARDING"])
        self.node.refresh_from_db()
        self.assertFalse(self.node.is_dispatch_active)  # the new episode is open again...
        self.assertEqual(service.run_detection(self.node), [])  # ...so its repeats are suppressed


class GrpcReplayTests(TestCase):
    """grpc_server.StreamTelemetry: a packet not newer than the stored readings is rejected."""

    def test_second_stream_over_the_same_hours_is_rejected(self):
        import os
        from datetime import datetime, timedelta, timezone

        import grpc_server
        import tunisovereign_pb2 as pb
        from signing import sign_packet

        owner = StakeholderUser.objects.create_user(username="farmer", password="Str0ng-Pass-2026")
        coop = CooperativeUnit.objects.create(name="Coop Beja", governorate="Beja")
        ResourceNodePlot.objects.create(coop=coop, owner=owner, node_code="BJA-WH-001", crop_or_sector_type="CEREALS")
        now = datetime.now(timezone.utc)

        def stream(times):
            for t in times:
                ts = t.isoformat()
                yield pb.TelemetryPacket(node_code="BJA-WH-001", metric_type="PRICE", value=1.0, iso_timestamp=ts,
                                         signature_hmac=sign_packet(os.environ["GRPC_HMAC_SECRET"], "BJA-WH-001",
                                                                    "PRICE", 1.0, ts))

        first = [now - timedelta(minutes=m) for m in (30, 20, 10)]
        self.assertEqual(grpc_server.Service().StreamTelemetry(stream(first), None).accepted_count, 3)
        again = first + [now]  # same hours again + one new reading
        self.assertEqual(grpc_server.Service().StreamTelemetry(stream(again), None).accepted_count, 1)
        self.assertEqual(TelemetryReading.objects.count(), 4)


@override_settings(ML_MODEL_PATH=Path(MODEL_DIR) / "test_detector.joblib")
class RestIngestionTests(APITestCase):
    def test_rest_reading_is_tagged_rest_and_does_not_crash_detection(self):
        user = StakeholderUser.objects.create_user(username="agent", password="Str0ng-Pass-2026",
                                                   role="AGENT_SERVICE")
        coop = CooperativeUnit.objects.create(name="Coop Kebili", governorate="Kebili")
        node = ResourceNodePlot.objects.create(coop=coop, owner=user, node_code="KBL-WH-001",
                                               crop_or_sector_type="DATES")
        self.client.force_authenticate(user)
        r = self.client.post("/api/v1/telemetry/", {"node": node.pk, "timestamp": "2026-11-20T10:00:00Z",
                                                    "metric_type": "PRICE", "value": 9.1})
        self.assertEqual(r.status_code, 201)
        self.assertEqual(TelemetryReading.objects.get().ingestion_protocol, "REST")
