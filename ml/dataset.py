"""Labeled synthetic dataset for Track 8 (warehouse telemetry).

Pure numpy/pandas: no Django import, so it can run anywhere (tests, notebooks, commands).

Why synthetic?  No real, labeled hoarding data exists. Labels are needed ONLY to
measure Precision / Recall / F1. The detectors themselves never see the labels
(IsolationForest is unsupervised).

One row = one warehouse at one hour, with the 5 metrics of the gRPC contract.
Same normal ranges as simulator/tunisian_simulator.py, so a model trained here
also works on the live simulator stream.
"""
import numpy as np
import pandas as pd

METRICS = ["WEIGHT", "ACID", "HUMIDITY", "TEMP", "PRICE"]

# node_code -> (product, normal farm-gate price in TND/kg)
WAREHOUSES = {
    "SFX-WH-001": ("OLIVE_OIL", 18.0),
    "KBL-WH-001": ("DATES", 9.0),
    "BJA-WH-001": ("CEREALS", 1.2),
}

# Episodes injected in every warehouse: (type, start_day, duration_days).
# Each type appears once in each period of the time split:
# fit (days 0-40), validation (40-60) and test (60-90).
EPISODES = [
    ("HOARDING", 12, 5), ("MARKET_SHOCK", 23, 3), ("QUALITY_DRIFT", 31, 4),
    ("HOARDING", 41, 5), ("MARKET_SHOCK", 49, 3), ("QUALITY_DRIFT", 54, 4),
    ("HOARDING", 64, 5), ("MARKET_SHOCK", 74, 3), ("QUALITY_DRIFT", 82, 4),
]
N_GLITCHES = 4

# What the system MUST alert on.  MARKET_SHOCK (price up but goods keep moving)
# and SENSOR_GLITCH (one absurd value) are deliberate "hard negatives".
ALERT_TYPES = ("HOARDING", "QUALITY_DRIFT")
ACID_LIMIT = 0.8  # % free acidity: above it olive oil is no longer "extra virgin"


def generate_warehouse(node_code, product, base_price, start, days, rng):
    n = days * 24
    ts = pd.date_range(start, periods=n, freq="h", tz="UTC")
    hours = np.arange(n)
    diurnal = np.sin(2 * np.pi * ts.hour.to_numpy() / 24)

    # ---- 1. episode calendar (with +-2 days of random jitter per warehouse)
    kind = np.full(n, "", dtype=object)
    episode_id = np.full(n, -1)
    progress = np.zeros(n)  # 0 -> 1 inside an episode
    for e, (etype, day, dur) in enumerate(EPISODES):
        s = int((day + rng.uniform(-2, 2)) * 24)
        length = dur * 24
        kind[s:s + length] = etype
        episode_id[s:s + length] = e
        progress[s:s + length] = np.linspace(0, 1, length)

    # ---- 2. quality / storage metrics
    humidity = 55 + 8 * diurnal + rng.normal(0, 1.5, n)
    temp = 18 + 4 * diurnal + rng.normal(0, 0.7, n)
    acid = np.clip(rng.normal(0.6, 0.05, n), 0.1, None)
    drift = kind == "QUALITY_DRIFT"
    target_acid = rng.uniform(0.95, 1.1)
    acid[drift] += np.minimum(progress[drift] * 2, 1) * (target_acid - 0.6)  # ramps in the first half

    # ---- 3. stock: goods leave every hour, a truck restocks when the warehouse is low
    weight = np.empty(n)
    stock = 12000.0
    for i in range(n):
        outflow = rng.uniform(10, 20)          # ~360 kg/day -> ~33 days of cover when full
        if kind[i] == "HOARDING":
            outflow = 0.0                       # goods stay inside
        elif kind[i] == "MARKET_SHOCK":
            outflow *= 1.5                      # panic buying: goods leave faster
        stock -= outflow
        if stock < 3000 and kind[i] != "HOARDING":
            stock += 9000                       # delivery
        weight[i] = stock
    weight += rng.normal(0, 2, n)               # scale noise

    # ---- 4. price: weekly market-day cycle + slow drift + noise + episode effects
    weekly = 1 + 0.02 * np.sin(2 * np.pi * hours / (24 * 7))
    slow = np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    multiplier = np.ones(n)
    for e, (etype, _, _) in enumerate(EPISODES):
        if etype not in ("HOARDING", "MARKET_SHOCK"):
            continue
        idx = np.where(episode_id == e)[0]
        peak = rng.uniform(1.30, 1.45) if etype == "HOARDING" else rng.uniform(1.25, 1.35)
        if etype == "HOARDING":
            ramp = np.minimum(np.linspace(0, 1, len(idx)) / 0.4, 1) * (peak - 1) + 1  # squeeze, then hold
        else:
            ramp = np.minimum(np.linspace(0, 1, len(idx)) * 6, 1) * (peak - 1) + 1  # jump in ~12h
        multiplier[idx] = ramp
        after = np.arange(idx[-1] + 1, min(idx[-1] + 25, n))         # back to normal in 24h
        multiplier[after] = np.linspace(peak, 1, len(after))
    price = base_price * weekly * slow * multiplier * (1 + rng.normal(0, 0.004, n))

    # ---- 5. sensor glitches: one absurd price, outside any episode
    free = np.where(kind == "")[0]
    free = free[(free > 24 * 8) & (free < n - 24)]
    for i in rng.choice(free, N_GLITCHES, replace=False):
        price[i] *= 3
        kind[i] = "SENSOR_GLITCH"

    is_anomaly = (kind == "HOARDING") | ((kind == "QUALITY_DRIFT") & (acid > ACID_LIMIT))
    return pd.DataFrame({
        "node_code": node_code, "product": product, "timestamp": ts,
        "WEIGHT": weight, "ACID": acid, "HUMIDITY": humidity, "TEMP": temp, "PRICE": price,
        "anomaly_type": kind.astype(str), "episode_id": episode_id, "is_anomaly": is_anomaly,
    })


def generate_dataset(days=90, seed=42, start="2026-08-01"):
    """Wide labeled dataset: one row per warehouse per hour. Same seed -> same data."""
    rng = np.random.default_rng(seed)
    parts = [generate_warehouse(code, product, price, start, days, rng)
             for code, (product, price) in WAREHOUSES.items()]
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    df = generate_dataset()
    print(df.shape)
    print(df.groupby("anomaly_type").size())
    print("anomaly rate:", round(df.is_anomaly.mean(), 4))
