"""The 3 modular agent skills (DS2 week 2, days 6-7).

Names from the week-2 plan, with the Track 8 names as aliases:
  DarjaDialectParserSkill                                   (Darja / NLP parsing)
  TelemetryAnomalySkill  = SpeculativeHoardingDetectorSkill  (domain analysis, uses the ML module)
  ZKContractSettlementSkill = ZKOriginAndQualityCertifierSkill (ZK commitment + smart-contract call)
The fair-margin price logic is the MCP tool compute_fair_margin_price (mcp_server/).
"""
from .base import BaseAgentSkill, SkillError, SkillResult
from .darja_parser import DarjaDialectParserSkill
from .telemetry_anomaly import SpeculativeHoardingDetectorSkill, TelemetryAnomalySkill
from .zk_settlement import ZKContractSettlementSkill, ZKOriginAndQualityCertifierSkill

ALL_SKILLS = [DarjaDialectParserSkill, TelemetryAnomalySkill, ZKContractSettlementSkill]
REGISTRY = {skill.name: skill for skill in ALL_SKILLS}

__all__ = ["BaseAgentSkill", "SkillError", "SkillResult", "DarjaDialectParserSkill", "TelemetryAnomalySkill",
           "SpeculativeHoardingDetectorSkill", "ZKContractSettlementSkill", "ZKOriginAndQualityCertifierSkill",
           "ALL_SKILLS", "REGISTRY"]
