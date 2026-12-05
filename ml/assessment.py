"""Turn the detector's output for the latest point into a verdict an agent can act on.

Pure (no Django): shared by the MCP tool assess_hoarding_risk and by the
TelemetryAnomalySkill, so both always answer the same way.
"""
import math

from .detectors import COVER_DAYS_LIMIT, PRICE_SPIKE_LIMIT
from .forecast import forecast_price_change

VERDICTS = {"CRITICAL": "SPECULATIVE_HOARDING", "LOW": "STATISTICAL_DEVIATION_ONLY", "NONE": "NORMAL"}
ADVICE = {
    "CRITICAL": "Stock retained and price spiking: compute the fair-margin price and match direct "
                "co-op buyers to release the stock.",
    "MEDIUM": "Early warning: notify the regional auditor and keep monitoring.",
    "LOW": "Single statistical deviation: no action, keep monitoring.",
    "NONE": "Normal market behaviour.",
}


def _num(value, digits=3):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else round(value, digits)


def no_data(node_code):
    return {"node_code": node_code, "verdict": "NO_DATA", "severity": "", "evidence": [],
            "recommendation": "No telemetry yet: start the simulator or check the gRPC ingestion."}


def assess_features(feats, detector, node_code):
    """feats: build_features() output for ONE warehouse. Judges its latest point."""
    if feats is None or feats.empty:
        return no_data(node_code)
    result = detector.detect(feats).iloc[-1]
    last = feats.iloc[-1]
    severity = result["severity"] or "NONE"
    verdict = VERDICTS.get(severity) or result["anomaly_type"] or "SUSPECTED"

    change = _num(last["price_change_pct"] * 100, 1)
    cover = _num(last["days_of_cover"], 1)
    # plain-language evidence: what an LLM (or an auditor) can quote back
    evidence = []
    if change is not None:
        evidence.append(f"Price is {change:+.1f}% vs its 14-day median (alert above +{PRICE_SPIKE_LIMIT:.0%}).")
    if cover is not None:
        evidence.append(f"Stock would last {cover:.0f} days at the current outflow (alert above {COVER_DAYS_LIMIT:.0f}).")
    evidence.append(f"Z-score flag: {bool(result['z_flag'])}; IsolationForest flag: {bool(result['if_flag'])}.")

    return {
        "node_code": node_code, "verdict": verdict, "severity": severity,
        "isolation_forest_score": _num(result["if_score"], 4),
        "z_score_flag": bool(result["z_flag"]), "isolation_forest_flag": bool(result["if_flag"]),
        "price_vs_14d_median_pct": change,
        "days_of_cover": cover,
        "latest_price_tnd_kg": _num(last["PRICE"]),
        "latest_stock_kg": _num(last["WEIGHT"], 1),
        "latest_acidity_pct": _num(last["ACID"]),
        "thresholds": {"days_of_cover": COVER_DAYS_LIMIT, "price_spike_pct": PRICE_SPIKE_LIMIT * 100},
        "forecasted_price_change_24h_pct": _num(
            forecast_price_change(feats.set_index("timestamp")["PRICE"]) * 100, 1),
        "evidence": evidence,
        "recommendation": ADVICE[severity],
    }
