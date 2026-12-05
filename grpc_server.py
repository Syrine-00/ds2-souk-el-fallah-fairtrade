import os
from concurrent import futures
from datetime import datetime

import django
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()  # also loads .env (see config/settings.py)

import grpc
import tunisovereign_pb2 as pb
import tunisovereign_pb2_grpc as pb_grpc
from core.models import ResourceNodePlot, TelemetryReading
from core.signals import telemetry_batch_ingested
from signing import verify_packet

HMAC_SECRET = os.getenv("GRPC_HMAC_SECRET")
if not HMAC_SECRET:
    raise SystemExit("GRPC_HMAC_SECRET is missing in .env")


class Service(pb_grpc.TelemetryIngestServiceServicer):

    def StreamTelemetry(self, request_iterator, context):
        count, rejected = 0, {"bad_signature": 0, "unknown_node": 0, "bad_metric": 0}
        nodes = {}  # node_code -> node, so we hit the DB once per node, not once per packet
        first_ts = None

        for p in request_iterator:
            # 1. Integrity: drop any packet not signed with the shared secret
            if not verify_packet(HMAC_SECRET, p.node_code, p.metric_type, p.value,
                                 p.iso_timestamp, p.signature_hmac):
                rejected["bad_signature"] += 1
                continue
            # 2. Validity: known metric and known node
            if p.metric_type not in TelemetryReading.MetricType.values:
                rejected["bad_metric"] += 1
                continue
            if p.node_code not in nodes:
                nodes[p.node_code] = ResourceNodePlot.objects.filter(node_code=p.node_code).first()
            node = nodes[p.node_code]
            if node is None:
                rejected["unknown_node"] += 1
                continue

            ts = datetime.fromisoformat(p.iso_timestamp)
            first_ts = ts if first_ts is None else min(first_ts, ts)
            TelemetryReading.objects.create(
                node=node,
                timestamp=ts,
                metric_type=p.metric_type,
                value=p.value,
                ingestion_protocol="gRPC",
            )
            count += 1

        print(f"Stream done: accepted={count} rejected={rejected}")

        # Week 2: one signal per stream -> the ML app runs the detector once on the new data.
        # send_robust: if detection fails, the readings are still stored and acknowledged.
        anomaly = False
        if count:
            codes = [code for code, node in nodes.items() if node is not None]
            for receiver, result in telemetry_batch_ingested.send_robust(
                    sender=self.__class__, node_codes=codes, since=first_ts):
                if isinstance(result, Exception):
                    print(f"Detection error in {receiver.__name__}: {result!r}")
                elif result:
                    anomaly = True
                    for event in result:
                        print(f"ANOMALY {event.severity} {event.anomaly_type} on {event.node.node_code}")
        # agent_thread_id is filled in Week 3 (LangGraph agent)
        return pb.IngestAck(accepted_count=count, anomaly_triggered=anomaly)

    def TriggerUrgentAudit(self, request, context):
        return pb.AuditResponse(status="QUEUED", tx_hash="")


if __name__ == "__main__":
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    pb_grpc.add_TelemetryIngestServiceServicer_to_server(Service(), server)
    server.add_insecure_port("[::]:50051")
    server.start()
    print("gRPC server on :50051")
    server.wait_for_termination()
