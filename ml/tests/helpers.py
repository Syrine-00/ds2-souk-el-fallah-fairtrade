"""Readings shaped like the live gRPC simulator (50 steps of 10 minutes)."""
import math
import random
from datetime import datetime, timedelta, timezone


def simulator_readings(node_code="SFX-WH-001", hoarding=False, n=50, seed=42):
    rng = random.Random(seed)
    start = datetime.now(timezone.utc) - timedelta(minutes=10 * n)
    weight, price, rows = 12000.0, 18.0, []
    for i in range(n):
        t = start + timedelta(minutes=10 * i)
        spike = hoarding and i > n * 0.7
        weight -= 0 if spike else rng.uniform(1, 4)
        price *= 1.02 if spike else 1.0
        diurnal = math.sin(t.hour / 24 * 2 * math.pi)
        for metric, value in [("WEIGHT", weight), ("ACID", rng.gauss(0.6, 0.05)),
                              ("HUMIDITY", 55 + 8 * diurnal), ("TEMP", 18 + 4 * diurnal),
                              ("PRICE", price + rng.gauss(0, 0.1))]:
            rows.append({"node_code": node_code, "timestamp": t, "metric_type": metric, "value": value})
    return rows
