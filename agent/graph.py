"""The SoukElFallah agent loop: a cyclic LangGraph StateGraph (week 3).

  intake -> mcp_context -> ml_verification -> [policy gate] -> fair_price_and_buyers
         -> zk_prover <-(self-correction: cap the sale and retry)
         -> human_approval (INTERRUPT: an auditor approves) -> smart_contract -> explain -> record

Each node is a plain function: it reads the shared state and returns only the fields it changes.
The routing functions (policy_gate, after_zk, after_approval) decide the next node.
Nothing here re-implements week 2: the nodes call the 3 skills, the SoukTraceMCP server
(over the MCP protocol) and the ML detector; week 3 adds the graph, the LLM, the approval,
the blockchain transaction and the persistence.
"""
import json
import operator
from datetime import datetime, timezone
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agent import llm, mcp_client
from skills import DarjaDialectParserSkill, TelemetryAnomalySkill, ZKContractSettlementSkill

MAX_ZK_ATTEMPTS = 3
PRODUCTS = ("OLIVE_OIL", "DATES", "CEREALS")


class AgentState(TypedDict, total=False):
    # input
    thread_id: str
    trigger_source: str          # "Darja_Text" (REST / command) or "gRPC_Alert"
    message: str
    node_code: str
    oversell: bool               # demo switch: plan a sale 25% too large to show self-correction
    # filled by the nodes
    intent: dict
    policy: dict
    ml: dict
    fair_price: dict
    buyers: dict
    sold_kg: float
    zk: dict
    zk_attempts: int
    approval: dict
    tx: dict
    recommendation: str
    explanation: str
    confidence: float
    execution_id: int
    # lists that every node APPENDS to (operator.add) instead of replacing
    mcp_calls: Annotated[list, operator.add]
    skills_used: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]


def _trace(node, summary):
    return [{"node": node, "summary": summary, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}]


# ---------------------------------------------------------------- helpers (database)
def _find_warehouse(node_code, intent):
    from core.models import ResourceNodePlot
    nodes = ResourceNodePlot.objects.select_related("coop", "owner")
    if node_code:
        return nodes.filter(node_code=node_code).first()
    if intent.get("product") and intent.get("governorate"):
        return nodes.filter(crop_or_sector_type=intent["product"],
                            coop__governorate__iexact=intent["governorate"]).first()
    return None


def _latest_value(node, metric):
    reading = node.readings.filter(metric_type=metric).order_by("-timestamp").first()
    return reading.value if reading else None


# ---------------------------------------------------------------- LLM helpers
def _llm_extract(message):
    """Ask the LLM for the fields the rule-based parser missed. Returns only validated values."""
    answer = llm.ask_llm(
        "You extract data from Tunisian farmers' messages (Darja in Arabizi or Arabic script, French). "
        "Answer ONLY with JSON: {\"product\": \"OLIVE_OIL\"|\"DATES\"|\"CEREALS\"|null, "
        "\"quantity_kg\": number|null, \"governorate\": string|null, \"acidity_pct\": number|null}. "
        "Convert tonnes to kg (1 tonne = 1000 kg, 1 qantar = 100 kg). Use null when not stated.",
        message, json_mode=True, max_tokens=150)
    clean = {}
    if answer.get("product") in PRODUCTS:
        clean["product"] = answer["product"]
    if isinstance(answer.get("quantity_kg"), (int, float)) and answer["quantity_kg"] > 0:
        clean["quantity_kg"] = float(answer["quantity_kg"])
    if (isinstance(answer.get("governorate"), str)  # small models sometimes write the word "null"
            and answer["governorate"].strip().lower() not in ("", "null", "none", "unknown", "n/a")):
        clean["governorate"] = answer["governorate"].strip().title()
    if isinstance(answer.get("acidity_pct"), (int, float)) and 0 <= answer["acidity_pct"] < 20:
        clean["acidity_pct"] = float(answer["acidity_pct"])
    return clean


# ---------------------------------------------------------------- nodes
def intake(state: AgentState):
    """1. Understand the request. The Darja skill (rules) and the LLM both read the message:
    the rule result is kept when it found a value, the LLM fills what the rules missed.
    Then the warehouse record completes the rest (product, stock, acidity)."""
    result = DarjaDialectParserSkill().run({"text": state["message"]})
    intent = dict(result.output) if result.ok else {"intent": "UNKNOWN", "confidence": 0.0}
    notes = [f"parser: {intent.get('intent')} (confidence {intent.get('confidence')})"]

    try:
        extracted = _llm_extract(state["message"])
        filled = {k: v for k, v in extracted.items() if intent.get(k) is None}
        intent.update(filled)
        intent["llm"] = {"model": llm.describe(), "extracted": extracted, "filled": sorted(filled)}
        notes.append(f"LLM {llm.describe()} read {sorted(extracted) or 'nothing'}, filled {sorted(filled) or 'nothing'}")
    except Exception as exc:  # the run goes on: no price, verdict or transaction depends on the LLM
        intent["llm"] = {"model": llm.describe(), "error": str(exc)[:300]}
        notes.append(f"LLM ERROR ({exc})")

    warehouse = _find_warehouse(state.get("node_code"), intent)
    if warehouse:
        # The warehouse record is a fact from the database: it wins over what the parser or the LLM
        # read (a small LLM can invent a product when the message names none, e.g. a gRPC alert).
        for field, value in (("product", warehouse.crop_or_sector_type), ("governorate", warehouse.coop.governorate)):
            if intent.get(field) and str(intent[field]).lower() != str(value).lower():
                notes.append(f"{field} '{intent[field]}' from the message ignored: {warehouse.node_code} holds '{value}'")
            intent[field] = value
        # Quantity: the stock measured by the warehouse scale is trusted. A gRPC alert is written by a
        # machine (no farmer quantity in it): release the whole stock. A farmer may sell part of the
        # stock, but never more than the scale measures.
        stock = _latest_value(warehouse, "WEIGHT")
        stated = intent.get("quantity_kg")
        if stock and (state.get("trigger_source") == "gRPC_Alert" or not stated or stated > stock):
            if stated and stated != stock:
                notes.append(f"quantity {stated:g} kg from the message replaced by the measured stock {stock:.0f} kg")
            intent["quantity_kg"] = stock
        if intent.get("acidity_pct") is None:
            intent["acidity_pct"] = _latest_value(warehouse, "ACID")
        intent["owner_ref"] = warehouse.owner.username  # private: goes into the commitment, never on-chain
        notes.append(f"warehouse {warehouse.node_code}")

    missing = [k for k in ("product", "quantity_kg", "governorate") if not intent.get(k)]
    if not warehouse:
        missing.append("warehouse")
    intent["missing_for_action"] = missing
    return {"intent": intent, "node_code": warehouse.node_code if warehouse else "",
            "skills_used": ["darja_dialect_parser"], "trace": _trace("intake", "; ".join(notes))}


def mcp_context(state: AgentState):
    """2. Fetch the governorate's fair-margin policy from the MCP server (a Resource)."""
    uri = f"souktrace://governorate/{state['intent']['governorate']}/price-policy"
    policy = mcp_client.read_resource(uri)
    return {"policy": policy, "mcp_calls": [f"resource {uri}"],
            "trace": _trace("mcp_context", f"max spread {policy['max_retail_spread_pct']}%, "
                                           f"max holding {policy['max_holding_days']} days")}


def ml_verification(state: AgentState):
    """3. Is the warehouse really hoarding? TelemetryAnomalySkill = IsolationForest + Z-score + rules."""
    result = TelemetryAnomalySkill().run({"node_code": state["node_code"]})
    ml = result.output if result.ok else {"verdict": "ERROR", "severity": "", "evidence": [result.error],
                                          "recommendation": result.error}
    return {"ml": ml, "skills_used": ["telemetry_anomaly"],
            "trace": _trace("ml_verification", f"{ml['verdict']} {ml.get('severity', '')}: "
                                               + " ".join(ml.get("evidence", [])[:2]))}


def fair_price_and_buyers(state: AgentState):
    """Plan the release: is the margin fair, and which co-op buyers take the stock? (2 MCP Tools)"""
    intent, policy, ml = state["intent"], state["policy"], state["ml"]
    product = intent["product"]
    fair = mcp_client.call_tool(
        "compute_fair_margin_price", product=product, governorate=intent["governorate"],
        farm_gate_price=policy["reference_farm_gate_price_tnd_kg"][product],
        retail_price=ml["latest_price_tnd_kg"], acidity_pct=intent.get("acidity_pct"))
    buyers = mcp_client.call_tool("match_direct_coop_buyers", product=product,
                                  quantity_kg=intent["quantity_kg"], governorate=intent["governorate"])
    sold = buyers["allocated_kg"] * (1.25 if state.get("oversell") else 1)
    names = ", ".join(f"{m['buyer_id']} {m['allocated_kg']:.0f} kg" for m in buyers["matches"])
    return {"fair_price": fair, "buyers": buyers, "sold_kg": sold,
            "mcp_calls": ["tool compute_fair_margin_price", "tool match_direct_coop_buyers"],
            "trace": _trace("fair_price_and_buyers", f"{fair['verdict']} (ceiling {fair['fair_retail_ceiling_tnd_kg']}"
                                                     f" TND/kg); planned sale {sold:.0f} kg to {names}")}


def zk_prover(state: AgentState):
    """4. Commitment + quota check. On a quota breach, cap the sale: the graph loops back here."""
    intent, attempts = state["intent"], state.get("zk_attempts", 0) + 1
    result = ZKContractSettlementSkill().run({
        "node_code": state["node_code"], "product": intent["product"], "governorate": intent["governorate"],
        "lot_kg": intent["quantity_kg"], "sold_kg": state["sold_kg"], "acidity_pct": intent.get("acidity_pct"),
        "owner_ref": intent.get("owner_ref", ""), "agent_thread_id": state["thread_id"]})
    zk = result.output
    update = {"zk": zk, "zk_attempts": attempts, "skills_used": ["zk_contract_settlement"],
              "trace": _trace(f"zk_prover (attempt {attempts})", f"{zk['status']}: {zk['reason']}")}
    if zk["status"] == "REJECTED_QUOTA_BREACH":
        # self-correction: never sell more than the lot nor more than the buyers really take
        update["sold_kg"] = min(state["buyers"]["allocated_kg"], intent["quantity_kg"])
    return update


def human_approval(state: AgentState):
    """5. Approval gate: the graph STOPS here (interrupt) until an auditor answers.
    The question is saved in the PostgreSQL checkpoint, so the answer can come hours later."""
    zk, buyers = state["zk"], state["buyers"]
    decision = interrupt({
        "question": "Approve this on-chain settlement?",
        "node_code": state["node_code"], "product": state["intent"]["product"],
        "sold_kg": round(state["sold_kg"], 1), "lot_kg": state["intent"]["quantity_kg"],
        "buyers": [m["buyer_id"] for m in buyers["matches"]], "average_price_tnd_kg": buyers["average_price_tnd_kg"],
        "commitment_hash": zk["commitment_hash"], "quality_grade": zk["public_inputs"]["quality_grade"]})
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else False
    by = decision.get("by", "") if isinstance(decision, dict) else ""
    return {"approval": {"approved": approved, "by": by},
            "trace": _trace("human_approval", f"{'approved' if approved else 'rejected'} by {by or 'unknown'}")}


def smart_contract(state: AgentState):
    """6. Send the transaction to TuniSovereignLedger (Web3.py), then read it back to verify it."""
    from blockchain import ledger

    commitment, governorate, thread_id, allocated, max_quota = state["zk"]["contract_call"]["args"]
    payout = round(state["sold_kg"] * (state["buyers"]["average_price_tnd_kg"] or 0) * 1000)  # millimes
    tx = ledger.anchor_settlement(commitment, governorate, thread_id, allocated, max_quota, payout)
    tx["payout_millimes"] = payout
    if tx["status"] == "ANCHORED":
        tx["verification"] = ledger.verify_on_chain(commitment, governorate, thread_id, allocated, max_quota)
        _mark_dispatch(state["node_code"], tx["contract_address"])
        summary = f"ANCHORED in block {tx['block_number']}, tx {tx['tx_hash'][:12]}..., verified {tx['verification']['verified']}"
    else:
        summary = f"{tx['status']}: {tx.get('reason', '')}"
    return {"tx": tx, "trace": _trace("smart_contract", summary)}


def _mark_dispatch(node_code, contract_address):
    from core.models import ResourceNodePlot
    node = ResourceNodePlot.objects.select_related("coop").get(node_code=node_code)
    node.is_dispatch_active = True  # the stock is being released to the buyers
    node.save(update_fields=["is_dispatch_active"])
    node.coop.contract_address = contract_address
    node.coop.save(update_fields=["contract_address"])


def explain(state: AgentState):
    """Write the outcome: a deterministic recommendation, plus an LLM explanation for the farmer."""
    intent, ml, tx = state.get("intent", {}), state.get("ml", {}), state.get("tx", {})
    if intent.get("missing_for_action"):
        text = f"Ask the farmer for: {', '.join(intent['missing_for_action'])}."
    elif ml.get("verdict") != "SPECULATIVE_HOARDING":
        text = f"No settlement: {ml.get('verdict')}. {ml.get('recommendation', '')}"
    elif state.get("zk", {}).get("status") != "READY_TO_ANCHOR":
        text = f"No settlement: {state['zk']['reason']}"
    elif not state.get("approval", {}).get("approved"):
        text = "Settlement rejected by the auditor: nothing was sent to the blockchain."
    elif tx.get("status") != "ANCHORED":
        text = f"The smart contract refused the settlement: {tx.get('reason', tx.get('status'))}."
    else:
        buyers = state["buyers"]
        text = (f"Release {state['sold_kg']:.0f} kg of {intent['product']} from {state['node_code']} to "
                f"{', '.join(m['buyer_id'] for m in buyers['matches'])} at {buyers['average_price_tnd_kg']} TND/kg "
                f"(fair ceiling {state['fair_price']['fair_retail_ceiling_tnd_kg']}). Producer payout "
                f"{tx['payout_millimes'] / 1000:.2f} TND anchored in block {tx['block_number']}.")

    facts = {"decision": text, "verdict": ml.get("verdict"), "evidence": ml.get("evidence", []),
             "fair_price": state.get("fair_price", {}).get("explanation"), "tx_status": tx.get("status")}
    try:
        explanation = llm.ask_llm(
            "You explain decisions of a Tunisian fair-trade platform to farmers. Use ONLY the facts given, "
            "never invent numbers. Write 2-3 short sentences in French, then one short sentence in "
            "Tunisian Darja written in Arabizi.", json.dumps(facts, ensure_ascii=False), max_tokens=250)
        note = f"LLM {llm.describe()}"
    except Exception as exc:  # shown as an error, never disguised as an LLM answer
        explanation, note = f"[LLM unavailable: {exc}]", "LLM ERROR"
    confidence = 0.3 if intent.get("missing_for_action") else round(0.5 + 0.5 * float(intent.get("confidence", 0)), 2)
    return {"recommendation": text, "explanation": explanation, "confidence": confidence,
            "trace": _trace("explain", f"{note}: {text}")}


def record(state: AgentState):
    """7. Persist the run in Django: AgentLoopExecution, and OnChainZKReceipt when a transaction was anchored."""
    from core.models import AgentLoopExecution, OnChainZKReceipt

    final = state["recommendation"]
    if state.get("explanation"):
        final = f"{final}\n\n{state['explanation']}"
    execution = AgentLoopExecution.objects.create(
        thread_id=state["thread_id"], trigger_source=state.get("trigger_source", "Darja_Text"),
        darja_transcript=state.get("message", ""), parsed_intent_json=state.get("intent", {}),
        mcp_tools_invoked=state.get("mcp_calls", []), skills_executed=state.get("skills_used", []),
        final_recommendation=final, confidence_score=state.get("confidence", 0.0))
    tx = state.get("tx", {})
    if tx.get("status") == "ANCHORED":
        OnChainZKReceipt.objects.create(
            agent_execution=execution, zk_commitment_hash=state["zk"]["commitment_hash"],
            public_inputs_json={**state["zk"]["public_inputs"], "payout_millimes": tx["payout_millimes"],
                                "contract_address": tx["contract_address"], "chain_id": tx["chain_id"]},
            tx_hash=tx["tx_hash"], block_number=tx["block_number"], network_name=tx["network"],
            is_verified_on_chain=tx["verification"]["verified"])
    return {"execution_id": execution.pk, "trace": _trace("record", f"AgentLoopExecution #{execution.pk} saved")}


# ---------------------------------------------------------------- routing (conditional edges)
def after_intake(state: AgentState):
    return "explain" if state["intent"]["missing_for_action"] else "mcp_context"


def policy_gate(state: AgentState):
    """Act only on a confirmed hoarding case; anything else ends with advice."""
    return "fair_price_and_buyers" if state["ml"].get("verdict") == "SPECULATIVE_HOARDING" else "explain"


def after_zk(state: AgentState):
    if state["zk"]["status"] == "READY_TO_ANCHOR":
        return "human_approval"
    return "zk_prover" if state["zk_attempts"] < MAX_ZK_ATTEMPTS else "explain"  # the cycle


def after_approval(state: AgentState):
    return "smart_contract" if state["approval"]["approved"] else "explain"


# ---------------------------------------------------------------- the graph
def build_graph(checkpointer):
    builder = StateGraph(AgentState)
    for name, function in [("intake", intake), ("mcp_context", mcp_context), ("ml_verification", ml_verification),
                           ("fair_price_and_buyers", fair_price_and_buyers), ("zk_prover", zk_prover),
                           ("human_approval", human_approval), ("smart_contract", smart_contract),
                           ("explain", explain), ("record", record)]:
        builder.add_node(name, function)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", after_intake, ["mcp_context", "explain"])
    builder.add_edge("mcp_context", "ml_verification")
    builder.add_conditional_edges("ml_verification", policy_gate, ["fair_price_and_buyers", "explain"])
    builder.add_edge("fair_price_and_buyers", "zk_prover")
    builder.add_conditional_edges("zk_prover", after_zk, ["human_approval", "zk_prover", "explain"])
    builder.add_conditional_edges("human_approval", after_approval, ["smart_contract", "explain"])
    builder.add_edge("smart_contract", "explain")
    builder.add_edge("explain", "record")
    builder.add_edge("record", END)
    return builder.compile(checkpointer=checkpointer)
