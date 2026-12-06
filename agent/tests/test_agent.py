"""Tests of the LangGraph agent. Run:  python manage.py test agent

- Graph tests use the real skills, the real ML detector and a real PostgreSQL test database.
  MemorySaver keeps the graph state in RAM; the MCP calls go to the same business functions the
  MCP server exposes (domain.py), in-process, so the tests are fast. test_mcp_client below
  checks the real stdio MCP server separately.
- PostgresSaverTests checks the real checkpointer: a run stopped at the approval gate is resumed
  by a NEW graph object, which only works if the state was saved in PostgreSQL.
- Tests that need the blockchain are skipped when Anvil is not running (docker compose up -d anvil).
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from django.test import TestCase, override_settings
from langgraph.checkpoint.memory import MemorySaver

from agent import graph, llm, mcp_client, runner
from blockchain import ledger
from mcp_server import domain

MODEL_DIR = tempfile.mkdtemp()
ANVIL = ledger.is_chain_available()
MESSAGE = "3andi 2000 kg zit zitoun f Sfax, acidity 0.6"


def fake_read_resource(uri):  # souktrace://governorate/<g>/price-policy
    return domain.price_policy(uri.split("/")[3])


def fake_call_tool(name, **arguments):
    return getattr(domain, name)(**arguments).model_dump(mode="json")


def fake_llm(system_prompt, user_prompt, json_mode=False, max_tokens=400):
    """Stand-in for the LLM in the graph tests only (fast, same answer every time).
    The real LLM is tested by RealLLMTests and by: python manage.py check_llm"""
    if json_mode:
        return {"product": None, "quantity_kg": None, "governorate": None, "acidity_pct": None}
    return "Explication de test."


def llm_reachable():
    try:
        llm.ask_llm("Answer with the single word OK.", "ping", max_tokens=5)
        return True
    except Exception:
        return False


@override_settings(ML_MODEL_PATH=Path(MODEL_DIR) / "test_detector.joblib")
@mock.patch.object(graph.llm, "ask_llm", side_effect=fake_llm)  # deterministic in the graph tests
@mock.patch.object(graph.mcp_client, "call_tool", side_effect=fake_call_tool)
@mock.patch.object(graph.mcp_client, "read_resource", side_effect=fake_read_resource)
class AgentGraphTests(TestCase):
    def setUp(self):
        from core.models import CooperativeUnit, ResourceNodePlot, StakeholderUser, TelemetryReading
        from ml import service
        from ml.tests.helpers import simulator_readings

        service.reset_detector()
        owner = StakeholderUser.objects.create_user(username="farmer_sfax", password="Str0ng-Pass-2026")
        coop = CooperativeUnit.objects.create(name="Coop Sfax", governorate="Sfax")
        for code, hoarding in [("SFX-WH-001", True), ("SFX-WH-002", False)]:
            node = ResourceNodePlot.objects.create(coop=coop, owner=owner, node_code=code,
                                                   crop_or_sector_type="OLIVE_OIL")
            TelemetryReading.objects.bulk_create(
                TelemetryReading(node=node, timestamp=r["timestamp"], metric_type=r["metric_type"], value=r["value"])
                for r in simulator_readings(node_code=code, hoarding=hoarding))
        self.saver = MemorySaver()

    def start(self, **kwargs):
        kwargs.setdefault("message", MESSAGE)
        return runner.start_agent(checkpointer=self.saver, **kwargs)

    def test_hoarding_case_stops_at_the_human_approval_gate(self, *_):
        run = self.start(node_code="SFX-WH-001")
        self.assertEqual(run["status"], "WAITING_APPROVAL")
        self.assertEqual(run["next_node"], ["human_approval"])
        self.assertEqual(run["ml_verdict"], "SPECULATIVE_HOARDING")
        self.assertEqual(run["zk_status"], "READY_TO_ANCHOR")
        self.assertEqual(run["approval_request"]["lot_kg"], 2000)
        self.assertEqual(run["skills_used"], ["darja_dialect_parser", "telemetry_anomaly", "zk_contract_settlement"])
        self.assertIn("tool match_direct_coop_buyers", run["mcp_calls"])
        self.assertIsNone(run["execution_id"])  # nothing saved before the decision

    def test_oversell_is_self_corrected_by_the_zk_loop(self, *_):
        run = self.start(node_code="SFX-WH-001", oversell=True)
        zk_steps = [s for s in run["trace"] if s["node"].startswith("zk_prover")]
        self.assertEqual(len(zk_steps), 2)  # attempt 1 rejected, attempt 2 ok
        self.assertIn("REJECTED_QUOTA_BREACH", zk_steps[0]["summary"])
        self.assertIn("READY_TO_ANCHOR", zk_steps[1]["summary"])
        self.assertLessEqual(run["approval_request"]["sold_kg"], run["approval_request"]["lot_kg"])

    def test_rejection_by_the_auditor_sends_nothing_on_chain(self, *_):
        from core.models import AgentLoopExecution
        run = self.start(node_code="SFX-WH-001")
        with mock.patch("blockchain.ledger.anchor_settlement") as anchor:
            done = runner.resume_agent(run["thread_id"], approved=False, by="auditor_sfax", checkpointer=self.saver)
        anchor.assert_not_called()
        self.assertEqual(done["status"], "COMPLETED")
        self.assertIn("rejected by the auditor", done["recommendation"])
        execution = AgentLoopExecution.objects.get(pk=done["execution_id"])
        self.assertFalse(hasattr(execution, "zk_receipt"))

    def test_normal_warehouse_ends_at_the_policy_gate(self, *_):
        run = self.start(node_code="SFX-WH-002")
        self.assertEqual(run["status"], "COMPLETED")
        self.assertNotEqual(run["ml_verdict"], "SPECULATIVE_HOARDING")
        self.assertNotIn("zk_prover", [s["node"].split(" ")[0] for s in run["trace"]])
        self.assertTrue(run["recommendation"].startswith("No settlement"))

    def test_incomplete_message_asks_for_more(self, *_):
        run = self.start(message="salam, chnowa el jdid?")
        self.assertEqual(run["status"], "COMPLETED")
        self.assertIn("warehouse", run["recommendation"])

    def test_llm_fills_what_the_parser_missed(self, *_):
        with mock.patch.object(graph.llm, "ask_llm", side_effect=[
                {"product": "OLIVE_OIL", "quantity_kg": 2000, "governorate": "Sfax", "acidity_pct": 0.6}]) as ask:
            run = self.start(message="3andi barcha zit fil mahzen", node_code="SFX-WH-001")
        self.assertEqual(run["intent"]["quantity_kg"], 2000)
        self.assertIn("quantity_kg", run["intent"]["llm"]["filled"])
        self.assertEqual(ask.call_count, 1)  # explain not reached yet (waiting for approval)

    def test_warehouse_record_wins_over_an_invented_llm_product(self, *_):
        # seen in a real Ollama run: an alert naming no product, the LLM answered CEREALS
        with mock.patch.object(graph.llm, "ask_llm", side_effect=[
                {"product": "CEREALS", "quantity_kg": None, "governorate": "Beja", "acidity_pct": None}]):
            run = self.start(message="Alerte capteurs gRPC sur SFX-WH-001", node_code="SFX-WH-001")
        self.assertEqual(run["intent"]["product"], "OLIVE_OIL")
        self.assertEqual(run["intent"]["governorate"], "Sfax")
        self.assertIn("ignored", run["trace"][0]["summary"])
        with mock.patch.object(graph.llm, "ask_llm", return_value={"governorate": "Null"}):  # seen with Ollama
            self.assertNotIn("governorate", graph._llm_extract("Alerte capteurs gRPC sur SFX-WH-002"))

    def test_measured_stock_wins_over_a_wrong_quantity(self, *_):
        from core.models import TelemetryReading
        stock = TelemetryReading.objects.filter(node__node_code="SFX-WH-001", metric_type="WEIGHT") \
            .order_by("-timestamp").first().value
        with mock.patch.object(graph.llm, "ask_llm", side_effect=[{"quantity_kg": 2}]):  # "002" misread
            run = self.start(message="Alerte capteurs gRPC sur SFX-WH-001", node_code="SFX-WH-001",
                             trigger_source="gRPC_Alert")
        self.assertEqual(run["intent"]["quantity_kg"], stock)
        run = self.start(message="3andi 999999 kg zit f Sfax", node_code="SFX-WH-001")  # more than the scale
        self.assertEqual(run["intent"]["quantity_kg"], stock)
        self.assertIn("measured stock", run["trace"][0]["summary"])

    def test_llm_error_is_visible_and_does_not_block(self, *_):
        with mock.patch.object(graph.llm, "ask_llm", side_effect=llm.LLMError("Ollama is not reachable")):
            run = self.start(node_code="SFX-WH-002")
        self.assertIn("error", run["intent"]["llm"])
        self.assertTrue(run["explanation"].startswith("[LLM unavailable"))
        self.assertEqual(run["status"], "COMPLETED")

    @unittest.skipUnless(ANVIL, "Anvil not running: docker compose up -d anvil")
    def test_approved_settlement_is_anchored_and_saved(self, *_):
        from core.models import AgentLoopExecution
        run = self.start(node_code="SFX-WH-001")
        done = runner.resume_agent(run["thread_id"], approved=True, by="auditor_sfax", checkpointer=self.saver)
        self.assertEqual(done["tx"]["status"], "ANCHORED")
        receipt = AgentLoopExecution.objects.get(pk=done["execution_id"]).zk_receipt
        self.assertEqual(receipt.tx_hash, done["tx"]["tx_hash"])
        self.assertEqual(receipt.block_number, done["tx"]["block_number"])
        self.assertEqual(receipt.network_name, "Foundry-Anvil-Local")
        self.assertTrue(receipt.is_verified_on_chain)
        self.assertEqual(receipt.agent_execution.thread_id, run["thread_id"])


@override_settings(ML_MODEL_PATH=Path(MODEL_DIR) / "test_detector.joblib")
@mock.patch.object(graph.llm, "ask_llm", side_effect=fake_llm)
@mock.patch.object(graph.mcp_client, "call_tool", side_effect=fake_call_tool)
@mock.patch.object(graph.mcp_client, "read_resource", side_effect=fake_read_resource)
class PostgresSaverTests(AgentGraphTests):
    """Same setup, but the state lives in PostgreSQL and every call opens a NEW graph + connection."""

    def start(self, **kwargs):
        kwargs.setdefault("message", MESSAGE)
        return runner.start_agent(**kwargs)  # checkpointer=None -> PostgresSaver

    def test_hoarding_case_stops_at_the_human_approval_gate(self, *_):
        run = self.start(node_code="SFX-WH-001")
        self.assertEqual(run["status"], "WAITING_APPROVAL")
        again = runner.get_run(run["thread_id"])  # new connection, new graph: state read from PostgreSQL
        self.assertEqual(again["status"], "WAITING_APPROVAL")
        self.assertEqual(again["approval_request"]["commitment_hash"], run["approval_request"]["commitment_hash"])
        with mock.patch("blockchain.ledger.anchor_settlement") as anchor:
            done = runner.resume_agent(run["thread_id"], approved=False, by="auditor_sfax")
        anchor.assert_not_called()
        self.assertEqual(done["status"], "COMPLETED")

    # the other scenarios are already covered with MemorySaver
    test_oversell_is_self_corrected_by_the_zk_loop = None
    test_rejection_by_the_auditor_sends_nothing_on_chain = None
    test_normal_warehouse_ends_at_the_policy_gate = None
    test_incomplete_message_asks_for_more = None
    test_llm_fills_what_the_parser_missed = None
    test_llm_error_is_visible_and_does_not_block = None
    test_warehouse_record_wins_over_an_invented_llm_product = None
    test_measured_stock_wins_over_a_wrong_quantity = None
    test_approved_settlement_is_anchored_and_saved = None


class RoutingTests(unittest.TestCase):
    """The conditional edges, alone (no database)."""

    def test_policy_gate(self):
        self.assertEqual(graph.policy_gate({"ml": {"verdict": "SPECULATIVE_HOARDING"}}), "fair_price_and_buyers")
        self.assertEqual(graph.policy_gate({"ml": {"verdict": "QUALITY_DRIFT"}}), "explain")

    def test_zk_loop_stops_after_max_attempts(self):
        breach = {"zk": {"status": "REJECTED_QUOTA_BREACH"}}
        self.assertEqual(graph.after_zk({**breach, "zk_attempts": 1}), "zk_prover")
        self.assertEqual(graph.after_zk({**breach, "zk_attempts": graph.MAX_ZK_ATTEMPTS}), "explain")
        self.assertEqual(graph.after_zk({"zk": {"status": "READY_TO_ANCHOR"}, "zk_attempts": 1}), "human_approval")

    def test_approval(self):
        self.assertEqual(graph.after_approval({"approval": {"approved": True}}), "smart_contract")
        self.assertEqual(graph.after_approval({"approval": {"approved": False}}), "explain")


class McpClientTests(unittest.TestCase):
    """The real SoukTraceMCP server, started as a child process over stdio."""

    def test_resource_and_tool_over_stdio(self):
        policy = mcp_client.read_resource("souktrace://governorate/Sfax/price-policy")
        self.assertEqual(policy["governorate"], "Sfax")
        fair = mcp_client.call_tool("compute_fair_margin_price", product="OLIVE_OIL", governorate="Sfax",
                                    farm_gate_price=14.0, retail_price=23.8, acidity_pct=0.6)
        self.assertEqual(fair["verdict"], "EXCESSIVE_MARGIN")


class RealLLMTests(unittest.TestCase):
    """The REAL configured LLM (Ollama or Groq), no mock. Skipped if it does not answer."""

    @unittest.skipUnless(llm_reachable(), "LLM not reachable: start Ollama (or set GROQ_API_KEY) - see check_llm")
    def test_extracts_a_darja_message(self):
        answer = graph._llm_extract("3andi 2000 kg zit zitoun f Sfax")
        self.assertEqual(answer.get("product"), "OLIVE_OIL")
        self.assertEqual(answer.get("quantity_kg"), 2000)
