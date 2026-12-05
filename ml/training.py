"""Train the production detector (pure Python, no Django).

The forest is fitted on the clean reference rows of the synthetic history (novelty
detection). DEFAULT_CONTAMINATION is the value selected by the evaluation harness
(see reports/ml_evaluation.md: smallest contamination within 0.01 F1 of the best).
"""
from .dataset import generate_dataset
from .detectors import HoardingDetector, IsolationForestDetector
from .features import build_features

DEFAULT_CONTAMINATION = 0.08


def train_detector(seed=42, days=90, contamination=DEFAULT_CONTAMINATION):
    feats = build_features(generate_dataset(days=days, seed=seed))
    detector = HoardingDetector(iforest=IsolationForestDetector(contamination=contamination))
    detector.fit(feats, reference=feats["anomaly_type"] == "")
    return detector
