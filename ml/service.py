"""Bridge between Django (database) and the pure ML code.

run_detection(node): load the node's recent readings -> features -> detector
-> one AnomalyAndForecastEvent per new alert type (with the 24h price forecast).
"""
import logging
import threading
from datetime import timedelta
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.utils import timezone

from core.models import AnomalyAndForecastEvent

from .detectors import SEVERITY_RANK, HoardingDetector
from .features import build_features, readings_to_wide
from .forecast import forecast_price_change
from .training import train_detector

log = logging.getLogger(__name__)

HISTORY = timedelta(days=15)      # 14-day baseline + 1 day margin
DEDUP_WINDOW = timedelta(hours=6)  # same node + same type within 6h = same episode, not a new event
HOARDING_TYPES = ("SPECULATIVE_HOARDING", "SPECULATION_SUSPECTED")  # episodes the agent can settle

_detector = None
_lock = threading.Lock()  # the gRPC server calls us from several threads


def get_detector():
    """Load the trained model once per process. If the file is missing, train and save it
    (a few seconds) so the platform never fails just because train_detector was not run."""
    global _detector
    with _lock:
        if _detector is None:
            path = Path(settings.ML_MODEL_PATH)
            if path.exists():
                _detector = HoardingDetector.load(path)
            else:
                log.warning("No model at %s: training one now (python manage.py train_detector)", path)
                _detector = train_detector()
                _detector.save(path)
        return _detector


def reset_detector():
    """Forget the cached model (after re-training, or in tests)."""
    global _detector
    with _lock:
        _detector = None


def load_features(node):
    latest = node.readings.order_by("-timestamp").values_list("timestamp", flat=True).first()
    if latest is None:
        return None
    rows = list(node.readings.filter(timestamp__gte=latest - HISTORY)
                .values("timestamp", "metric_type", "value"))
    df = pd.DataFrame(rows)
    df["node_code"] = node.node_code
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return build_features(readings_to_wide(df))


def _utc(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def run_detection(node, since=None):
    """Detect on the node's recent history; only alerts at/after `since` create events."""
    feats = load_features(node)
    if feats is None or feats.empty:
        return []
    result = get_detector().detect(feats)
    if since is not None:
        result = result[result["timestamp"] >= _utc(since)]
    alerts = result[result["is_alert"]]
    if alerts.empty:
        return []

    # the early warning is redundant once the confirmed hoarding alert fires
    if (alerts["anomaly_type"] == "SPECULATIVE_HOARDING").any():
        alerts = alerts[alerts["anomaly_type"] != "SPECULATION_SUSPECTED"]

    forecast = forecast_price_change(feats.set_index("timestamp")["PRICE"])
    # Week 3: when the agent settles a hoarding episode on-chain it sets is_dispatch_active (stock released).
    # Hoarding seen AFTER that is a new episode, even within 6h. While an episode is still open (agent
    # running, or waiting for the auditor) repeats stay suppressed: no duplicate events, no duplicate runs.
    node.refresh_from_db(fields=["is_dispatch_active"])
    episode_closed = node.is_dispatch_active
    events = []
    for anomaly_type, rows in alerts.groupby("anomaly_type"):
        recent = AnomalyAndForecastEvent.objects.filter(
            node=node, anomaly_type=anomaly_type, detected_at__gte=timezone.now() - DEDUP_WINDOW).exists()
        if recent and not (episode_closed and anomaly_type in HOARDING_TYPES):
            continue
        worst = (rows.assign(rank=rows["severity"].map(SEVERITY_RANK))
                 .sort_values(["rank", "if_score"], ascending=False).iloc[0])
        score = 0.0 if pd.isna(worst["if_score"]) else round(float(worst["if_score"]), 4)
        event = AnomalyAndForecastEvent.objects.create(
            node=node, anomaly_type=anomaly_type, severity=worst["severity"],
            isolation_forest_score=score, forecasted_price_change=round(forecast, 4))
        log.warning("%s %s on %s (score %.3f, 24h forecast %+.1f%%)",
                    event.severity, anomaly_type, node.node_code, score, forecast * 100)
        events.append(event)
    if episode_closed and any(e.anomaly_type in HOARDING_TYPES for e in events):
        node.is_dispatch_active = False  # stock retained again: a new episode is open
        node.save(update_fields=["is_dispatch_active"])
    return events
