"""Skill 2 - TelemetryAnomalySkill, a.k.a. SpeculativeHoardingDetectorSkill (rubric 4.3: domain analysis).

Answers one question for the agent: "is this warehouse hoarding right now, and why?"
It does not re-implement anything: it feeds readings to the week-2 ML module
(features -> Rolling Z-Score + IsolationForest -> decision layer) and returns the verdict
built by ml.assessment, the same function the MCP tool assess_hoarding_risk uses.

Two ways to call it:
  - readings=[...]  : the readings are given (unit tests, a gRPC batch, a replay) -> no database needed
  - node_code="..." : the skill loads the last 15 days of that warehouse from PostgreSQL (Django)
"""
from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from .base import BaseAgentSkill, SkillError

METRICS = Literal["WEIGHT", "ACID", "HUMIDITY", "TEMP", "PRICE"]


class Reading(BaseModel):
    timestamp: datetime
    metric_type: METRICS
    value: float


class TelemetryInput(BaseModel):
    node_code: str = Field(min_length=1, description="Warehouse code, e.g. SFX-WH-001")
    readings: list[Reading] | None = Field(
        None, description="Readings to judge. Leave empty to load the warehouse's history from the database.")

    @model_validator(mode="after")
    def enough_readings(self):
        if self.readings is not None and len({r.timestamp for r in self.readings}) < 8:
            raise ValueError("at least 8 distinct timestamps are needed to compute rolling features")
        return self


class HoardingAssessment(BaseModel):
    node_code: str
    verdict: str = Field(description="SPECULATIVE_HOARDING, SPECULATION_SUSPECTED, QUALITY_DRIFT, "
                                     "STATISTICAL_DEVIATION_ONLY, NORMAL or NO_DATA")
    severity: str
    isolation_forest_score: float | None = None
    z_score_flag: bool | None = None
    isolation_forest_flag: bool | None = None
    price_vs_14d_median_pct: float | None = None
    days_of_cover: float | None = None
    latest_price_tnd_kg: float | None = None
    latest_stock_kg: float | None = None
    latest_acidity_pct: float | None = None
    forecasted_price_change_24h_pct: float | None = None
    evidence: list[str]
    recommendation: str
    source: Literal["given_readings", "database"]


class TelemetryAnomalySkill(BaseAgentSkill):
    name = "telemetry_anomaly"
    description = ("Judge whether a warehouse is hoarding (stock kept > 45 days while the price is > 25% above "
                   "normal) using the ML detector; returns a verdict, its evidence and a 24h price forecast.")
    category = "domain-analysis"
    input_model = TelemetryInput
    output_model = HoardingAssessment

    def __init__(self, detector=None):
        self._detector = detector  # injectable for tests; otherwise the trained production model

    def _get_detector(self):
        if self._detector is None:
            try:  # inside Django: the cached production model (ml/artifacts)
                from ml.service import get_detector
                self._detector = get_detector()
            except Exception:  # outside Django (tests, scripts): train on the synthetic history
                from ml.training import train_detector
                self._detector = train_detector()
        return self._detector

    def execute(self, data: TelemetryInput) -> HoardingAssessment:
        from ml.assessment import assess_features
        from ml.features import build_features, readings_to_wide

        if data.readings is not None:
            long = pd.DataFrame([r.model_dump() for r in data.readings])
            long["node_code"] = data.node_code
            long["timestamp"] = pd.to_datetime(long["timestamp"], utc=True)
            feats, source = build_features(readings_to_wide(long)), "given_readings"
        else:
            feats, source = self._load_from_database(data.node_code), "database"
        return HoardingAssessment(**assess_features(feats, self._get_detector(), data.node_code), source=source)

    @staticmethod
    def _load_from_database(node_code):
        try:
            from core.models import ResourceNodePlot
            from ml.service import load_features
        except Exception as exc:
            raise SkillError("No readings given and Django is not available to load them.") from exc
        node = ResourceNodePlot.objects.filter(node_code=node_code).first()
        if node is None:
            raise SkillError(f"Unknown warehouse '{node_code}'.")
        return load_features(node)


SpeculativeHoardingDetectorSkill = TelemetryAnomalySkill  # Track 8 name for the same skill
