"""Evaluation harness: Precision / Recall / F1 on labeled synthetic anomalies.

Protocol (time-based, never random):
  days  0-40  fit IsolationForest for tuning
  days 40-60  validation: pick the contamination with the best F1
  days  0-60  final fit with the chosen contamination
  days 60-90  TEST: numbers reported below, never used for any choice
A random split would put "future" rows in training and give fake-good scores.

Three setups are compared: Z-score alone, IsolationForest alone, combined decision.
IsolationForest is trained on the clean reference rows only (novelty detection); a 4th
line shows what happens if it is trained on the raw, contaminated history instead.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from .dataset import ALERT_TYPES, generate_dataset
from .detectors import HoardingDetector, IsolationForestDetector
from .features import build_features
from .forecast import forecast_price_change

TRAIN_DAYS, VALID_DAYS = 60, 20
CONTAMINATION_GRID = (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12)


def split_by_time(feats, start_day, end_day):
    t0 = feats["timestamp"].min()
    day = (feats["timestamp"] - t0).dt.total_seconds() / 86400
    return feats[(day >= start_day) & (day < end_day)].reset_index(drop=True)


def point_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def event_metrics(feats, y_pred):
    """Episode view: was each real episode caught at least once, and how many hours late?
    Plus the false-alarm rate on the hard negatives (market shock, sensor glitch)."""
    df = feats.assign(pred=np.asarray(y_pred))
    caught, delays = 0, []
    episodes = df[df["anomaly_type"].isin(ALERT_TYPES)].groupby(["node_code", "episode_id"])
    for _, ep in episodes:
        hits = ep[ep["pred"]]
        if len(hits):
            caught += 1
            labeled = ep[ep["is_anomaly"]]
            first_label = labeled["timestamp"].min() if len(labeled) else ep["timestamp"].min()
            delays.append(max(0.0, (hits["timestamp"].min() - first_label).total_seconds() / 3600))
    negatives = df[df["anomaly_type"].isin(["MARKET_SHOCK", "SENSOR_GLITCH"])]
    return {
        "episodes_caught": f"{caught}/{episodes.ngroups}",
        "mean_delay_hours": round(float(np.mean(delays)), 1) if delays else None,
        "false_alarm_rate_on_hard_negatives": round(float(negatives["pred"].mean()), 3) if len(negatives) else 0.0,
    }


def reference_mask(feats):
    """Rows of the 'audited clean period': no injected episode at all."""
    return feats["anomaly_type"] == ""


def tune_contamination(feats, grid=CONTAMINATION_GRID):
    fit_part = split_by_time(feats, 0, TRAIN_DAYS - VALID_DAYS)
    valid = split_by_time(feats, TRAIN_DAYS - VALID_DAYS, TRAIN_DAYS)
    scores = {}
    for c in grid:
        det = HoardingDetector(iforest=IsolationForestDetector(contamination=c))
        det.fit(fit_part, reference=reference_mask(fit_part))
        scores[c] = f1_score(valid["is_anomaly"], det.detect(valid)["is_alert"], zero_division=0)
    # parsimony: the SMALLEST contamination within 0.01 F1 of the best one
    # (fewer forest alarms for almost the same quality, less over-fitting to the validation slice)
    top = max(scores.values())
    best = min(c for c, f in scores.items() if f >= top - 0.01)
    return best, {str(k): round(float(v), 3) for k, v in scores.items()}


def evaluate_forecast(feats, every_hours=3):
    """Error of the 24h price-change forecast vs the naive 'no change' forecast,
    overall and during hoarding squeezes (where the agent needs it)."""
    rows = []
    for _, g in feats.groupby("node_code"):
        g = g.reset_index(drop=True)
        price = g.set_index("timestamp")["PRICE"]
        for i in range(24, len(price) - 24, every_hours):
            actual = price.iloc[i + 24] / price.iloc[i] - 1
            rows.append({"err": abs(forecast_price_change(price.iloc[: i + 1]) - actual),
                         "naive": abs(actual), "hoarding": g.loc[i, "anomaly_type"] == "HOARDING"})
    df = pd.DataFrame(rows)
    squeeze = df[df["hoarding"]]
    r = lambda v: round(float(v), 4)
    return {"mae_damped_trend": r(df["err"].mean()), "mae_naive_no_change": r(df["naive"].mean()),
            "median_ae_damped_trend": r(df["err"].median()), "median_ae_naive": r(df["naive"].median()),
            "mae_during_hoarding_trend": r(squeeze["err"].mean()),
            "mae_during_hoarding_naive": r(squeeze["naive"].mean())}


def run_evaluation(seed=42, days=90, plot_path=None):
    feats = build_features(generate_dataset(days=days, seed=seed))
    best_c, grid_scores = tune_contamination(feats)

    train = split_by_time(feats, 0, TRAIN_DAYS)
    detector = HoardingDetector(iforest=IsolationForestDetector(contamination=best_c))
    detector.fit(train, reference=reference_mask(train))
    test = split_by_time(feats, TRAIN_DAYS, days)
    result = detector.detect(test)
    y = test["is_anomaly"].to_numpy()

    # same forest trained on the raw history (anomalies included) - for comparison only
    raw_forest = IsolationForestDetector(contamination=best_c).fit(train)

    setups = {
        "Rolling Z-Score only": result["z_flag"].to_numpy(),
        "IsolationForest only": result["if_flag"].to_numpy(),
        "Combined decision (alerts)": result["is_alert"].to_numpy(),
        "IsolationForest trained on raw history": raw_forest.flag(test).to_numpy(),
    }
    if plot_path:
        from .plots import plot_warehouse
        plot_warehouse(test, result, "SFX-WH-001", plot_path)

    hoarding_rows = test["anomaly_type"] == "HOARDING"
    quality_rows = test["is_anomaly"] & (test["anomaly_type"] == "QUALITY_DRIFT")
    return {
        "dataset": {"seed": seed, "days": days, "warehouses": int(feats["node_code"].nunique()),
                    "rows": int(len(feats)), "test_rows": int(len(test)),
                    "test_anomaly_rate": round(float(y.mean()), 3)},
        "tuning": {"chosen_contamination": best_c, "validation_f1_by_contamination": grid_scores},
        "point_metrics": {name: point_metrics(y, pred) for name, pred in setups.items()},
        "event_metrics": {name: event_metrics(test, pred) for name, pred in setups.items()},
        "recall_by_type_combined": {
            "HOARDING": round(float(result["is_alert"][hoarding_rows].mean()), 3),
            "QUALITY_DRIFT": round(float(result["is_alert"][quality_rows].mean()), 3),
        },
        "forecast": evaluate_forecast(test),
    }


def to_markdown(report):
    d, t = report["dataset"], report["tuning"]
    lines = [
        "# ML evaluation - SoukElFallah hoarding detector", "",
        f"Synthetic labeled data: {d['warehouses']} warehouses x {d['days']} days, hourly, seed {d['seed']} "
        f"({d['rows']} rows). Test = last 30 days ({d['test_rows']} rows, {d['test_anomaly_rate']:.1%} anomalies).",
        f"IsolationForest contamination chosen on validation: **{t['chosen_contamination']}**.", "",
        "## Point metrics (test set)", "",
        "| Setup | Precision | Recall | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|",
    ]
    for name, m in report["point_metrics"].items():
        lines.append(f"| {name} | {m['precision']} | {m['recall']} | {m['f1']} | {m['tp']} | {m['fp']} | {m['fn']} |")
    lines += ["", "## Episode metrics (test set)", "",
              "| Setup | Episodes caught | Mean delay (h) | False alarms on market shocks / glitches |",
              "|---|---|---|---|"]
    for name, m in report["event_metrics"].items():
        lines.append(f"| {name} | {m['episodes_caught']} | {m['mean_delay_hours']} | "
                     f"{m['false_alarm_rate_on_hard_negatives']:.1%} |")
    r, f = report["recall_by_type_combined"], report["forecast"]
    lines += ["", f"Combined recall by type: hoarding {r['HOARDING']}, quality drift {r['QUALITY_DRIFT']}.", "",
              "## 24h price-change forecast (test set, errors in price fraction)", "",
              "| Forecaster | MAE all | Median AE all | MAE during hoarding |", "|---|---|---|---|",
              f"| Damped linear trend | {f['mae_damped_trend']} | {f['median_ae_damped_trend']} | {f['mae_during_hoarding_trend']} |",
              f"| Naive no-change | {f['mae_naive_no_change']} | {f['median_ae_naive']} | {f['mae_during_hoarding_naive']} |", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    rep = run_evaluation()
    print(to_markdown(rep))
    print(json.dumps(rep["tuning"], indent=2))
