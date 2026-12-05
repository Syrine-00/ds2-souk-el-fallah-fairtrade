"""The two detectors and the decision layer that combines them.

A. RollingZScoreDetector  - statistical, one metric at a time, fully explainable.
B. IsolationForestDetector - ML, unsupervised, looks at all features together.
C. HoardingDetector        - combines A + B + the Track 8 business rule
                             (stock kept > 45 days AND price > +25%) into a severity.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .features import FEATURE_COLUMNS

# Track 8 thresholds (DS2 spec, table 2) + EU/IOC olive-oil quality limit
COVER_DAYS_LIMIT = 45.0
PRICE_SPIKE_LIMIT = 0.25
ACID_LIMIT = 0.8
PERSISTENCE = 2  # a condition must hold on 2 consecutive points (filters one-off sensor glitches)

SEVERITY_RANK = {"": 0, "LOW": 1, "MEDIUM": 2, "CRITICAL": 3}


class RollingZScoreDetector:
    """|z| > threshold on any monitored z-score column (z computed in features.py)."""

    def __init__(self, threshold=3.0, columns=("price_zscore", "acid_zscore")):
        self.threshold = threshold
        self.columns = list(columns)

    def flag(self, feats):
        return (feats[self.columns].abs() > self.threshold).any(axis=1)


class IsolationForestDetector:
    """Unsupervised: random trees isolate rare points in few splits.
    No scaling needed: each split picks a random value inside one feature's range."""

    def __init__(self, contamination=0.02, n_estimators=200, random_state=42):
        self.features = list(FEATURE_COLUMNS)
        self.model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                                     random_state=random_state)

    @property
    def contamination(self):
        return self.model.contamination

    def fit(self, feats):
        X = feats[self.features].dropna()
        self.model.fit(X.to_numpy())
        return self

    def score(self, feats):
        """Anomaly score in (0, 1]: about 0.5 = normal, close to 1 = very isolated.
        (= the score of the original IsolationForest paper; sklearn returns its negative)."""
        X = feats[self.features]
        ok = X.notna().all(axis=1)
        scores = pd.Series(np.nan, index=feats.index)
        if ok.any():
            scores[ok] = -self.model.score_samples(X[ok].to_numpy())
        return scores

    def flag(self, feats):
        X = feats[self.features]
        ok = X.notna().all(axis=1)
        flags = pd.Series(False, index=feats.index)
        if ok.any():
            flags[ok] = self.model.predict(X[ok].to_numpy()) == -1
        return flags


def _persistent(condition, feats):
    """True only if the condition is also true on the previous point of the same warehouse."""
    previous = condition.groupby(feats["node_code"]).shift(1, fill_value=False)
    return condition & previous.astype(bool)


class HoardingDetector:
    """Decision layer.  Output columns per row:
    z_flag, if_flag, if_score, severity (''/LOW/MEDIUM/CRITICAL), anomaly_type, is_alert."""

    def __init__(self, zscore=None, iforest=None):
        self.zscore = zscore or RollingZScoreDetector()
        self.iforest = iforest or IsolationForestDetector()

    def fit(self, feats, reference=None):
        """reference: boolean mask of the rows known to be normal (an audited, clean period).
        Training only on them = NOVELTY detection: the forest learns what normal looks like,
        so anything unlike it - even a frequent pattern such as repeated hoarding - stays rare."""
        self.iforest.fit(feats[reference] if reference is not None else feats)
        return self

    def detect(self, feats):
        out = feats[["node_code", "timestamp"]].copy()
        z_flag = self.zscore.flag(feats)
        if_flag = self.iforest.flag(feats)
        cover = feats["days_of_cover"].fillna(0)
        change = feats["price_change_pct"].fillna(0)

        # CRITICAL: the spec rule, confirmed by at least one detector, on 2 points in a row
        hoarding = _persistent((cover > COVER_DAYS_LIMIT) & (change > PRICE_SPIKE_LIMIT)
                               & (if_flag | z_flag), feats)
        # MEDIUM: the forest finds the point abnormal AND goods stopped leaving (early warning,
        # before the price reaches +25%). A price rise alone is the market, not hoarding.
        suspect = _persistent(if_flag & (cover > COVER_DAYS_LIMIT), feats)
        # MEDIUM: oil no longer extra-virgin (regulatory limit), sustained
        quality = _persistent(feats["ACID"] > ACID_LIMIT, feats)
        # LOW: one statistical deviation only -> logged, no alert
        deviation = z_flag

        severity = np.select([hoarding, suspect | quality, deviation],
                             ["CRITICAL", "MEDIUM", "LOW"], default="")
        anomaly_type = np.select(
            [hoarding, quality, suspect, deviation],
            ["SPECULATIVE_HOARDING", "QUALITY_DRIFT", "SPECULATION_SUSPECTED", "STATISTICAL_DEVIATION"],
            default="")

        out["z_flag"] = z_flag.to_numpy()
        out["if_flag"] = if_flag.to_numpy()
        out["if_score"] = self.iforest.score(feats).to_numpy()
        out["severity"] = severity
        out["anomaly_type"] = anomaly_type
        out["is_alert"] = np.isin(severity, ["MEDIUM", "CRITICAL"])
        return out

    # ---- persistence: train once, reuse (never train inside a request)
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
