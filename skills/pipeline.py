"""Dry run of the week-3 agent loop, WITHOUT an LLM: the 3 skills + the MCP business tools,
chained in the order of the DS2 spec's Figure 2 (Track 8 version).

  1. Intake & Darja      DarjaDialectParserSkill       message -> product, quantity, governorate, acidity
  2. Context (MCP)       price policy + direct buyers  same functions the SoukTraceMCP resources/tools serve
  3. ML verification     TelemetryAnomalySkill         is the warehouse hoarding? (IsolationForest + Z-score)
  4. Policy gate         rule                          act only on a confirmed SPECULATIVE_HOARDING
  5. Fair price + buyers MCP tools                     fair-margin verdict, direct co-op buyers for the lot
  6. ZK prover           ZKContractSettlementSkill     commitment + contract call; on a quota breach the
                                                        loop CAPS the sale and retries (self-correction)
  7. Smart contract      (week 3: Web3.py sends the prepared anchorZKSettlement call)

The result has the fields of the AgentLoopExecution model, so week 3 can store it as is.
In week 3, LangGraph replaces this fixed sequence: an LLM decides the next node, calls the same
skills, and reaches steps 2 and 5 through the MCP protocol instead of direct imports.

    python -m skills.pipeline                    # simulated hoarding stream, default message
    python -m skills.pipeline --oversell         # shows the self-correction loop
    python -m skills.pipeline --text "..."       # your own Darja message
"""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_server import domain  # noqa: E402
from skills import DarjaDialectParserSkill, TelemetryAnomalySkill, ZKContractSettlementSkill  # noqa: E402

DEFAULT_MESSAGE = ("3andi 2 tonna zit zitoun fi sfax, l7moudha 0.6. el bayacha khaznin ezzit "
                   "w essoum tla3 24 dt, n7eb nbi3 direct")
MAX_ATTEMPTS = 3


class Trace:
    def __init__(self):
        self.steps = []

    def add(self, node, used, ok, summary, started):
        self.steps.append({"node": node, "used": used, "ok": ok, "summary": summary,
                           "ms": round((time.perf_counter() - started) * 1000, 1)})


def run_case(message, node_code="SFX-WH-001", readings=None, oversell=False, thread_id=None):
    thread_id = thread_id or f"souk-{uuid.uuid4().hex[:8]}"
    trace, tools, skills_used = Trace(), [], []

    # 1. Intake & Darja ------------------------------------------------------------
    t = time.perf_counter()
    parsed = DarjaDialectParserSkill().run({"text": message})
    skills_used.append("darja_dialect_parser")
    intent = parsed.output
    trace.add("1. intake_darja", "DarjaDialectParserSkill", parsed.ok,
              f"{intent['intent']}: {intent['product']}, {intent['quantity_kg']} kg, {intent['governorate']}, "
              f"acidity {intent['acidity_pct']} (confidence {intent['confidence']})", t)
    product = intent["product"] or "OLIVE_OIL"
    governorate = intent["governorate"] or "Sfax"
    lot_kg = intent["quantity_kg"]
    if lot_kg is None:
        return _finish(thread_id, message, intent, tools, skills_used, trace,
                       "Ask the farmer for the quantity of the lot (missing: quantity_kg).", 0.3)

    # 2. Context (what the MCP resources expose) -----------------------------------------
    t = time.perf_counter()
    policy = domain.price_policy(governorate)
    tools.append(f"resource souktrace://governorate/{governorate}/price-policy")
    trace.add("2. mcp_context", "price-policy resource", True,
              f"max spread {policy['max_retail_spread_pct']}%, max holding {policy['max_holding_days']} days, "
              f"reference farm-gate {policy['reference_farm_gate_price_tnd_kg'][product]} TND/kg", t)

    # 3. ML verification -----------------------------------------------------------------
    t = time.perf_counter()
    payload = {"node_code": node_code}
    if readings is not None:
        payload["readings"] = readings
    checked = TelemetryAnomalySkill().run(payload)
    skills_used.append("telemetry_anomaly")
    if not checked.ok:
        trace.add("3. ml_verification", "TelemetryAnomalySkill", False, checked.error, t)
        return _finish(thread_id, message, intent, tools, skills_used, trace,
                       f"Could not check {node_code}: {checked.error}", 0.2)
    ml = checked.output
    trace.add("3. ml_verification", "TelemetryAnomalySkill", True,
              f"{ml['verdict']} ({ml['severity']}): " + " ".join(ml["evidence"][:2]), t)

    # 4. Policy gate ---------------------------------------------------------------------
    t = time.perf_counter()
    confirmed = ml["verdict"] == "SPECULATIVE_HOARDING"
    trace.add("4. policy_gate", "rule", True,
              "hoarding confirmed -> release the stock through direct co-op buyers" if confirmed
              else f"no confirmed hoarding -> {ml['recommendation']}", t)
    if not confirmed:
        return _finish(thread_id, message, intent, tools, skills_used, trace, ml["recommendation"], 0.6)

    # 5. Fair price + direct buyers (the MCP tools) --------------------------------------
    t = time.perf_counter()
    fair = domain.compute_fair_margin_price(product, governorate,
                                            policy["reference_farm_gate_price_tnd_kg"][product],
                                            ml["latest_price_tnd_kg"], intent["acidity_pct"])
    buyers = domain.match_direct_coop_buyers(product, lot_kg, governorate)
    tools += ["tool compute_fair_margin_price", "tool match_direct_coop_buyers"]
    trace.add("5. fair_price_and_buyers", "MCP tools", True,
              f"{fair.verdict}: market {fair.retail_price_tnd_kg} vs fair ceiling {fair.fair_retail_ceiling_tnd_kg} "
              f"TND/kg; {buyers.allocated_kg:.0f} kg matched to "
              + ", ".join(f"{m.buyer_id} ({m.allocated_kg:.0f} kg @ {m.offered_price_tnd_kg})" for m in buyers.matches), t)

    # 6. ZK prover, with the self-correction loop ------------------------------------------
    sold = buyers.allocated_kg * (1.25 if oversell else 1)  # --oversell simulates a planning mistake
    zk = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        t = time.perf_counter()
        result = ZKContractSettlementSkill().run({
            "node_code": node_code, "product": product, "governorate": governorate, "lot_kg": lot_kg,
            "sold_kg": sold, "acidity_pct": intent["acidity_pct"], "agent_thread_id": thread_id})
        skills_used.append("zk_contract_settlement")
        zk = result.output
        trace.add(f"6. zk_prover (attempt {attempt})", "ZKContractSettlementSkill", result.ok,
                  f"{zk['status']}: {zk['reason']}", t)
        if zk["status"] == "READY_TO_ANCHOR":
            break
        sold = lot_kg  # self-correction: cap the allocation at the registered lot, then retry

    # 7. Smart contract (prepared, sent in week 3) -------------------------------------------
    t = time.perf_counter()
    call = zk["contract_call"]
    trace.add("7. smart_contract", "prepared call (Web3.py in week 3)", call is not None,
              f"{call['function']}(commitment {call['args'][0][:14]}..., {call['args'][1]}, "
              f"{call['args'][2]}, {call['args'][3]}, {call['args'][4]})" if call else "nothing to anchor", t)

    recommendation = (f"Release {sold:.0f} kg of {product} from {governorate} to direct co-op buyers at an average "
                      f"{buyers.average_price_tnd_kg} TND/kg (fair retail ceiling {fair.fair_retail_ceiling_tnd_kg}); "
                      f"anchor commitment {zk['commitment_hash'][:14]}... for the producer payout.")
    return _finish(thread_id, message, intent, tools, skills_used, trace, recommendation,
                   round(0.5 + 0.5 * intent["confidence"], 2), zk=zk)


def _finish(thread_id, message, intent, tools, skills_used, trace, recommendation, confidence, zk=None):
    """Same fields as core.models.AgentLoopExecution (+ the trace and the ZK result)."""
    return {"thread_id": thread_id, "trigger_source": "Darja_Text", "darja_transcript": message,
            "parsed_intent_json": intent, "mcp_tools_invoked": tools, "skills_executed": skills_used,
            "final_recommendation": recommendation, "confidence_score": confidence,
            "trace": trace.steps, "zk_settlement": zk}


def main():
    parser = argparse.ArgumentParser(description="Run the 3 skills as the week-3 agent will.")
    parser.add_argument("--text", default=DEFAULT_MESSAGE, help="Darja message from the farmer")
    parser.add_argument("--node", help="read this warehouse's telemetry from PostgreSQL (needs Django)")
    parser.add_argument("--normal", action="store_true", help="simulate a NORMAL stream instead of hoarding")
    parser.add_argument("--oversell", action="store_true", help="force a quota breach to show self-correction")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()

    readings = None
    if args.node:
        import os
        import django
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
        django.setup()
    else:
        from ml.tests.helpers import simulator_readings
        readings = [{k: r[k] for k in ("timestamp", "metric_type", "value")}
                    for r in simulator_readings(hoarding=not args.normal)]

    result = run_case(args.text, node_code=args.node or "SFX-WH-001", readings=readings, oversell=args.oversell)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return
    print(f"Thread {result['thread_id']} - message: {result['darja_transcript']}\n")
    for step in result["trace"]:
        print(f"{'OK ' if step['ok'] else 'NO '} {step['node']:<32} [{step['used']}] {step['ms']} ms")
        print(f"     {step['summary']}")
    print(f"\nRecommendation: {result['final_recommendation']}")
    print(f"Confidence: {result['confidence_score']}  |  skills: {', '.join(result['skills_executed'])}")


if __name__ == "__main__":
    main()
