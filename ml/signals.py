"""Receiver: run the anomaly detector each time a telemetry batch is stored."""
from django.dispatch import receiver

from core.models import ResourceNodePlot
from core.signals import telemetry_batch_ingested

from .service import run_detection


@receiver(telemetry_batch_ingested, dispatch_uid="ml_detect_on_ingest")
def detect_on_ingest(sender, node_codes, since=None, **kwargs):
    """Returns the AnomalyAndForecastEvent rows created (the gRPC server uses it
    to fill IngestAck.anomaly_triggered)."""
    events = []
    for node in ResourceNodePlot.objects.filter(node_code__in=node_codes):
        events += run_detection(node, since=since)
    return events
