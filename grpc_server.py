import os
from concurrent import futures
from datetime import datetime

import django
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()

import grpc
import tunisovereign_pb2 as pb
import tunisovereign_pb2_grpc as pb_grpc
from core.models import ResourceNodePlot, TelemetryReading


class Service(pb_grpc.TelemetryIngestServiceServicer):

    def StreamTelemetry(self, request_iterator, context):
        count = 0
        for p in request_iterator:
            node = ResourceNodePlot.objects.filter(node_code=p.node_code).first()
            if node is None or p.metric_type not in TelemetryReading.MetricType.values:
                continue
            TelemetryReading.objects.create(
                node=node,
                timestamp=datetime.fromisoformat(p.iso_timestamp),
                metric_type=p.metric_type,
                value=p.value,
                ingestion_protocol="gRPC",
            )
            count += 1
        return pb.IngestAck(accepted_count=count)

    def TriggerUrgentAudit(self, request, context):
        return pb.AuditResponse(status="QUEUED", tx_hash="")


server = grpc.server(futures.ThreadPoolExecutor(max_workers=5))
pb_grpc.add_TelemetryIngestServiceServicer_to_server(Service(), server)
server.add_insecure_port("[::]:50051")
server.start()
print("gRPC server on :50051")
server.wait_for_termination()