"""Read-only access to the SoukElFallah platform database (Django ORM) for the MCP server.

Django is started lazily, on the first database call, so the server still starts
(and its pure tools still work) when PostgreSQL is not running.
All functions here are SYNCHRONOUS; the MCP server calls them through
asgiref.sync_to_async because the Django ORM must not run inside an event loop.

Privacy by design: we expose warehouse / cooperative data, never the owner's
username, e-mail or wallet address.
"""
import math
import os
import sys
import threading
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_setup_lock = threading.Lock()
_ready = False


def setup_django():
    global _ready
    with _setup_lock:
        if _ready:
            return
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
        import django
        django.setup()  # also loads PROJECT_ROOT/.env (config/settings.py)
        _ready = True


def _num(value, digits=3):
    try:
        return None if value is None or math.isnan(float(value)) else round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _get_node(node_code):
    from core.models import ResourceNodePlot
    node = ResourceNodePlot.objects.select_related("coop").filter(node_code=node_code).first()
    if node is None:
        codes = ", ".join(ResourceNodePlot.objects.values_list("node_code", flat=True)) or "none"
        raise ValueError(f"Unknown warehouse '{node_code}'. Known warehouses: {codes}")
    return node


def _anomaly_dict(event):
    if event is None:
        return None
    return {"anomaly_type": event.anomaly_type, "severity": event.severity,
            "isolation_forest_score": event.isolation_forest_score,
            "forecasted_price_change_pct": _num(event.forecasted_price_change * 100, 1),
            "detected_at": event.detected_at.isoformat()}


def warehouse_status(node_code: str) -> dict:
    """Latest readings + ML features + latest anomaly of one warehouse."""
    setup_django()
    from ml.service import load_features

    node = _get_node(node_code)
    feats = load_features(node)
    base = {"node_code": node.node_code, "product": node.crop_or_sector_type,
            "cooperative": node.coop.name, "governorate": node.coop.governorate,
            "max_holding_days": node.coop.daily_quota_limit,
            "latest_anomaly": _anomaly_dict(node.anomalies.order_by("-detected_at").first())}
    if feats is None or feats.empty:
        return base | {"has_readings": False}
    last = feats.iloc[-1]
    return base | {
        "has_readings": True,
        "as_of": last["timestamp"].isoformat(),
        "readings_in_window": int(len(feats)),
        "stock_kg": _num(last["WEIGHT"], 1),
        "price_tnd_kg": _num(last["PRICE"]),
        "acidity_pct": _num(last["ACID"]),
        "humidity_pct": _num(last["HUMIDITY"], 1),
        "temperature_c": _num(last["TEMP"], 1),
        "price_vs_14d_median_pct": _num(last["price_change_pct"] * 100, 1),
        "outflow_kg_per_day": _num(last["outflow_kg_day"], 1),
        "days_of_cover": _num(last["days_of_cover"], 1),
    }


def recent_anomalies(hours: int = 24) -> dict:
    setup_django()
    from django.utils import timezone

    from core.models import AnomalyAndForecastEvent

    since = timezone.now() - timedelta(hours=hours)
    events = (AnomalyAndForecastEvent.objects.select_related("node__coop")
              .filter(detected_at__gte=since).order_by("-detected_at")[:100])
    items = [{"node_code": e.node.node_code, "governorate": e.node.coop.governorate,
              "product": e.node.crop_or_sector_type, **_anomaly_dict(e)} for e in events]
    return {"window_hours": hours, "count": len(items),
            "critical": sum(1 for i in items if i["severity"] == "CRITICAL"), "anomalies": items}


def assess_hoarding_risk(node_code: str) -> dict:
    """Run the week-2 detector on the warehouse's recent readings. Read-only: no event is stored.
    The verdict itself is built by ml.assessment, shared with the TelemetryAnomalySkill."""
    setup_django()
    from ml.assessment import assess_features
    from ml.service import get_detector, load_features

    node = _get_node(node_code)
    return assess_features(load_features(node), get_detector(), node_code)
