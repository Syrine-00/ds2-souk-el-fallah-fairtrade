"""Unit tests of the 3 skills and their base class (no database).
Run: python manage.py test skills     or     python -m unittest discover -s skills/tests -t ."""
import unittest

from ml.tests.helpers import simulator_readings
from skills import (REGISTRY, DarjaDialectParserSkill, SpeculativeHoardingDetectorSkill, TelemetryAnomalySkill,
                    ZKContractSettlementSkill, ZKOriginAndQualityCertifierSkill)
from skills.darja_parser import INTENTS
from skills.pipeline import run_case
from skills.zk_settlement import verify


def readings(hoarding):
    return [{k: r[k] for k in ("timestamp", "metric_type", "value")} for r in simulator_readings(hoarding=hoarding)]


class BaseSkillTests(unittest.TestCase):
    def test_registry_has_the_3_rubric_categories(self):
        self.assertEqual({s.category for s in REGISTRY.values()}, {"nlp", "domain-analysis", "zk-web3"})

    def test_track8_names_are_aliases(self):
        self.assertIs(SpeculativeHoardingDetectorSkill, TelemetryAnomalySkill)
        self.assertIs(ZKOriginAndQualityCertifierSkill, ZKContractSettlementSkill)

    def test_tool_schema_is_json_schema_for_llm_tool_calling(self):
        schema = DarjaDialectParserSkill.tool_schema()
        self.assertEqual(schema["name"], "darja_dialect_parser")
        self.assertIn("text", schema["parameters"]["properties"])

    def test_invalid_input_returns_an_error_instead_of_raising(self):
        result = ZKContractSettlementSkill().run({"node_code": "N1", "product": "BANANAS"})
        self.assertFalse(result.ok)
        self.assertIn("Invalid input", result.error)


class DarjaParserTests(unittest.TestCase):
    def parse(self, text):
        result = DarjaDialectParserSkill().run({"text": text})
        self.assertTrue(result.ok)
        return result.output

    def test_arabizi_harvest_registration(self):
        out = self.parse("3andi 2 tonna zit zitoun fi Sfax, l7moudha 0.6")
        self.assertEqual((out["intent"], out["product"], out["quantity_kg"], out["governorate"], out["acidity_pct"]),
                         ("REGISTER_HARVEST", "OLIVE_OIL", 2000.0, "Sfax", 0.6))
        self.assertEqual(out["missing_fields"], [])

    def test_arabic_script_with_tunisian_unit(self):
        out = self.parse("عندي 3 قنطار تمر في قبلي")  # 3 qantar of dates in Kebili
        self.assertEqual((out["product"], out["quantity_kg"], out["governorate"]), ("DATES", 300.0, "Kebili"))

    def test_hoarding_report_with_assimilated_article_and_price(self):
        out = self.parse("el bayacha khaznin ezzit fi sfax w essoum tla3 24 dt")
        self.assertEqual((out["intent"], out["product"], out["price_tnd_kg"]), ("REPORT_HOARDING", "OLIVE_OIL", 24.0))

    def test_arabic_hoarding_report_is_not_mistaken_for_a_price_remark(self):
        self.assertEqual(self.parse("البياشة يخزنو الزيت في صفاقس و السوم غالي")["intent"], "REPORT_HOARDING")

    def test_french_mixed_and_dialect_governorate(self):
        out = self.parse("n7eb nbi3 500 kg 9am7 men bja")
        self.assertEqual((out["intent"], out["product"], out["governorate"]), ("SELL_REQUEST", "CEREALS", "Beja"))

    def test_missing_fields_tell_the_agent_what_to_ask(self):
        out = self.parse("3andi zit")
        self.assertEqual(out["missing_fields"], ["quantity_kg", "governorate"])
        self.assertLess(out["confidence"], 1)

    def test_unrelated_message_is_unknown(self):
        out = self.parse("salam labes")
        self.assertEqual((out["intent"], out["confidence"]), ("UNKNOWN", 0.0))

    def test_no_arabic_keyword_contains_another_of_its_intent(self):
        for name, lexicon in INTENTS.items():
            words = lexicon["arabic"]
            self.assertFalse([(a, b) for a in words for b in words if a != b and b in a], name)


class TelemetryAnomalyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = TelemetryAnomalySkill()  # trains the detector once, outside Django

    def test_hoarding_stream_is_critical_with_evidence(self):
        out = self.skill.run({"node_code": "SFX-WH-001", "readings": readings(True)}).output
        self.assertEqual((out["verdict"], out["severity"]), ("SPECULATIVE_HOARDING", "CRITICAL"))
        self.assertGreater(out["price_vs_14d_median_pct"], 25)
        self.assertGreater(out["days_of_cover"], 45)
        self.assertEqual(len(out["evidence"]), 3)

    def test_normal_stream_is_normal(self):
        out = self.skill.run({"node_code": "SFX-WH-001", "readings": readings(False)}).output
        self.assertEqual(out["verdict"], "NORMAL")

    def test_too_few_readings_is_refused(self):
        result = self.skill.run({"node_code": "SFX-WH-001", "readings": readings(True)[:10]})
        self.assertFalse(result.ok)
        self.assertIn("8 distinct timestamps", result.error)


class ZKSettlementTests(unittest.TestCase):
    LOT = {"node_code": "SFX-WH-001", "product": "OLIVE_OIL", "governorate": "Sfax", "lot_kg": 2000,
           "sold_kg": 2000, "acidity_pct": 0.6, "owner_ref": "farmer_sfax", "agent_thread_id": "t-1"}

    def run_skill(self, **changes):
        result = ZKContractSettlementSkill().run({**self.LOT, **changes})
        self.assertTrue(result.ok)
        return result.output

    def test_commitment_is_a_bytes32_and_verifies(self):
        out = self.run_skill()
        self.assertRegex(out["commitment_hash"], r"^0x[0-9a-f]{64}$")
        self.assertTrue(verify(out["commitment_hash"], out["private_opening"]))

    def test_tampered_opening_fails_verification(self):
        out = self.run_skill()
        self.assertFalse(verify(out["commitment_hash"], {**out["private_opening"], "acidity_pct": 0.9}))

    def test_private_data_never_reaches_public_inputs_or_the_contract(self):
        out = self.run_skill()
        public = str(out["public_inputs"]) + str(out["contract_call"])
        self.assertNotIn("farmer_sfax", public)
        self.assertNotIn("0.6", public)  # exact acidity stays private; only the grade is public
        self.assertEqual(out["public_inputs"]["quality_grade"], "EXTRA_VIRGIN")

    def test_same_values_same_salt_same_commitment_random_salt_otherwise(self):
        self.assertEqual(self.run_skill(salt="ab" * 32)["commitment_hash"],
                         self.run_skill(salt="ab" * 32)["commitment_hash"])
        self.assertNotEqual(self.run_skill()["commitment_hash"], self.run_skill()["commitment_hash"])

    def test_contract_call_matches_the_solidity_signature(self):
        call = self.run_skill(sold_kg=1500)["contract_call"]
        self.assertEqual(call["function"], "anchorZKSettlement")
        self.assertEqual(call["args"][1:], ["Sfax", "t-1", 1500, 2000])

    def test_quota_breach_is_rejected_before_the_contract(self):
        out = self.run_skill(sold_kg=2500)
        self.assertEqual(out["status"], "REJECTED_QUOTA_BREACH")
        self.assertIsNone(out["contract_call"])

    def test_bad_acidity_gives_a_lower_grade(self):
        out = self.run_skill(acidity_pct=1.5)
        self.assertEqual((out["public_inputs"]["quality_grade"], out["public_inputs"]["meets_extra_virgin_limit"]),
                         ("VIRGIN", False))


class PipelineTests(unittest.TestCase):
    MESSAGE = "3andi 2 tonna zit zitoun fi sfax, l7moudha 0.6, el bayacha khaznin w essoum tla3"

    def test_hoarding_case_runs_all_7_steps_and_prepares_the_contract_call(self):
        result = run_case(self.MESSAGE, readings=readings(True))
        self.assertEqual(len(result["trace"]), 7)
        self.assertEqual(result["zk_settlement"]["status"], "READY_TO_ANCHOR")
        self.assertEqual(result["skills_executed"],
                         ["darja_dialect_parser", "telemetry_anomaly", "zk_contract_settlement"])

    def test_self_correction_loop_caps_an_oversold_allocation(self):
        result = run_case(self.MESSAGE, readings=readings(True), oversell=True)
        zk_steps = [s for s in result["trace"] if s["node"].startswith("6.")]
        self.assertEqual(len(zk_steps), 2)
        self.assertIn("REJECTED_QUOTA_BREACH", zk_steps[0]["summary"])
        self.assertEqual(result["zk_settlement"]["status"], "READY_TO_ANCHOR")

    def test_normal_market_stops_at_the_policy_gate(self):
        result = run_case(self.MESSAGE, readings=readings(False))
        self.assertEqual(result["trace"][-1]["node"], "4. policy_gate")
        self.assertIsNone(result["zk_settlement"])

    def test_missing_quantity_asks_the_farmer(self):
        result = run_case("el bayacha khaznin ezzit fi sfax", readings=readings(True))
        self.assertIn("quantity", result["final_recommendation"])


if __name__ == "__main__":
    unittest.main()
