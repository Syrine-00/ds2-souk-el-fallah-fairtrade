import math
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Make the project root importable, so both ways of launching work:
#   python simulator/tunisian_simulator.py      and      python -m simulator.tunisian_simulator
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import grpc
from dotenv import load_dotenv

import tunisovereign_pb2 as pb
import tunisovereign_pb2_grpc as pb_grpc
from signing import sign_packet

load_dotenv(ROOT / ".env")
SECRET = os.getenv("GRPC_HMAC_SECRET")
if not SECRET:
    raise SystemExit("GRPC_HMAC_SECRET is missing in .env")

random.seed(42)
NODE = sys.argv[sys.argv.index("--node") + 1] if "--node" in sys.argv else "SFX-WH-001"
N = 50                                  # 50 pas de 10 minutes
HOARDING = "--hoarding" in sys.argv     # active l'anomalie de spéculation


def packets():
    # the last step is "now": a second run always brings new readings (the server rejects older ones)
    start = datetime.now(timezone.utc) - timedelta(minutes=10 * (N - 1))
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
            ts = t.isoformat()
            yield pb.TelemetryPacket(
                node_code=NODE, metric_type=metric, value=value, iso_timestamp=ts,
                signature_hmac=sign_packet(SECRET, NODE, metric, value, ts),
            )


if __name__ == "__main__":
    with grpc.insecure_channel("localhost:50051") as ch:
        ack = pb_grpc.TelemetryIngestServiceStub(ch).StreamTelemetry(packets())
        print("Accepted:", ack.accepted_count, "of", N * 5, "| anomaly triggered:", ack.anomaly_triggered)
        if ack.accepted_count < N * 5:
            print("  (packets not newer than the warehouse's last stored reading are rejected as replays)")
        if ack.agent_thread_id:
            print("Agent started, thread_id:", ack.agent_thread_id)
