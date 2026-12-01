import math
import random
import sys
from datetime import datetime, timedelta, timezone

import grpc
import tunisovereign_pb2 as pb
import tunisovereign_pb2_grpc as pb_grpc

random.seed(42)
NODE = "SFX-WH-001"
N = 50                                  # 50 pas de 10 minutes
HOARDING = "--hoarding" in sys.argv     # active l'anomalie de spéculation


def packets():
    start = datetime.now(timezone.utc) - timedelta(minutes=10 * N)
    weight, price = 12000.0, 18.0
    for i in range(N):
        t = start + timedelta(minutes=10 * i)
        spike = HOARDING and i > N * 0.7
        weight -= 0 if spike else random.uniform(1, 4)   # hoarding : le stock ne sort plus
        price *= 1.02 if spike else 1.0                  # hoarding : le prix monte
        diurnal = math.sin(t.hour / 24 * 2 * math.pi)
        for metric, value in [
            ("WEIGHT", weight),
            ("ACID", random.gauss(0.6, 0.05)),
            ("HUMIDITY", 55 + 8 * diurnal),
            ("TEMP", 18 + 4 * diurnal),
            ("PRICE", price + random.gauss(0, 0.1)),
        ]:
            yield pb.TelemetryPacket(node_code=NODE, metric_type=metric,
                                     value=value, iso_timestamp=t.isoformat())


with grpc.insecure_channel("localhost:50051") as ch:
    ack = pb_grpc.TelemetryIngestServiceStub(ch).StreamTelemetry(packets())
    print("Accepted:", ack.accepted_count)