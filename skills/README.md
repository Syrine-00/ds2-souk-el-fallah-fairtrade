# Agent skills — Track 8 SoukElFallah (Week 2, days 6–7)

Three modular, unit-tested Python skills that the week-3 LangGraph agent will call, plus a
pipeline that already chains them in the order of the spec's agent loop (Figure 2), without an LLM.

| Class (week-2 plan name) | Track 8 alias | Rubric 4.3 category | What it does |
|---|---|---|---|
| `DarjaDialectParserSkill` | — | Darja / NLP parsing | Darja message → intent, product, quantity, price, acidity, governorate |
| `TelemetryAnomalySkill` | `SpeculativeHoardingDetectorSkill` | Domain analysis | Warehouse readings → hoarding verdict + evidence + 24 h forecast (uses the ML module) |
| `ZKContractSettlementSkill` | `ZKOriginAndQualityCertifierSkill` | ZK / Web3 settlement | Harvest lot → privacy-preserving commitment + `anchorZKSettlement` contract call |

The spec's third Track 8 name, `FairMarginPriceStabilizerSkill`, is already covered by the MCP tool
`compute_fair_margin_price` (`mcp_server/`), which the pipeline calls.

## 1. What a skill is, and why

A **skill** is a small, deterministic capability with a typed contract. The **agent** (an LLM inside
LangGraph, week 3) decides *which* skill to call and *when*; the skill does the work reliably.
Keeping skills out of the LLM means:

- the same input always gives the same output (unit-testable, explainable in the oral);
- no hallucinated numbers: prices, verdicts and hashes are computed, never generated;
- each skill can be reused by any node, any agent, or a plain script.

## 2. The base class (`skills/base.py`)

Every skill inherits `BaseAgentSkill` and declares five things:

```python
class ZKContractSettlementSkill(BaseAgentSkill):
    name = "zk_contract_settlement"          # the tool name an LLM sees
    description = "Build a privacy-preserving ..."
    category = "zk-web3"                      # rubric category
    input_model = ZKSettlementInput           # Pydantic v2 model
    output_model = ZKSettlementOutput         # Pydantic v2 model

    def execute(self, data): ...              # the only method a new skill writes
```

The agent never calls `execute()` directly; it calls **`run(payload)`**, which:

1. validates the payload against `input_model` (wrong type, missing field, negative weight → refused);
2. calls `execute()`;
3. validates the result against `output_model` (a skill cannot return a malformed answer);
4. returns a **`SkillResult`** envelope: `{skill, ok, output, error, duration_ms}`.

`run()` never raises for an expected problem (bad input, unknown warehouse): it returns `ok=False`
with a readable `error`, so the agent can **branch** on it (ask the farmer, re-plan) instead of crashing.
A real bug (any other exception) is *not* swallowed: it surfaces in the tests.

`tool_schema()` returns `{name, description, parameters}` with the JSON Schema of the input —
exactly what LLM tool-calling (Groq / OpenAI format, LangChain tools) expects. In week 3 the agent
gets its tool list from `skills.REGISTRY` without writing any schema by hand.

## 3. Skill 1 — `DarjaDialectParserSkill`

**Problem.** Farmers write Tunisian Darja three ways, often mixed in one message:

| Form | Example | Meaning |
|---|---|---|
| Arabizi (Latin letters + digits for Arabic sounds: 3 = ع, 7 = ح, 9 = ق) | `3andi 2 tonna zit` | I have 2 tonnes of oil |
| Arabic script | `عندي 3 قنطار تمر` | I have 3 qantar of dates |
| French words | `prix`, `acidité`, `kilo` | — |

**How it works — 4 steps.**

1. **Normalise:** lower case, remove French accents (`acidité` → `acidite`) and Arabic diacritics,
   single spaces.
2. **Intent:** count keyword hits per intent (`REGISTER_HARVEST`, `REPORT_HOARDING`, `REPORT_PRICE`,
   `SELL_REQUEST`); the most hits wins, ties broken by priority (a hoarding report beats a price remark).
   Latin keywords match whole words only, so `zit` never matches inside another word; Arabic keywords
   match as substrings because Arabic glues prefixes to words (`الزيت` = "the oil" contains `زيت`).
3. **Slots** with regular expressions: quantity + unit converted to kg (`tonna` ×1000, `قنطار` (qantar)
   ×100, litre of oil ×0.916), price in `dt`/`دينار`, acidity after `l7moudha`/`حموضة`/`acidité`,
   governorate including dialect forms (`9bili` → Kebili, `bja` → Beja).
4. **What is missing:** each intent has required fields; `missing_fields` tells the agent what to ask
   next, and `confidence = 0.4 + 0.6 × (fields found / fields required)`.

**Example.**

```
Input : "3andi 2 tonna zit zitoun fi sfax, l7moudha 0.6"
Output: intent REGISTER_HARVEST, product OLIVE_OIL, quantity_kg 2000, governorate Sfax,
        acidity_pct 0.6, missing_fields [], confidence 1.0
```

**Two bugs the tests caught (good oral material).** `ezzit` was not recognised: in Darja the
article assimilates (`el` + `zit` → `ezzit`), so those forms were added. And an Arabic hoarding
report was classified as a price remark because `السوم` contains `سوم` and counted twice; a unit
test now forbids an Arabic keyword that contains another of the same intent.

**Why rules and not an LLM?** Free, instant, offline, deterministic, testable. In week 3, Whisper
(speech → text) or an LLM can sit in front of it; this skill stays the reliable structured core.

## 4. Skill 2 — `TelemetryAnomalySkill` (alias `SpeculativeHoardingDetectorSkill`)

**Problem.** The agent needs one answer: *is this warehouse hoarding right now, and why?*

**How it works.** It re-implements nothing. It feeds readings to the week-2 ML module
(features → Rolling Z-Score + IsolationForest → decision layer) and returns the verdict built by
`ml/assessment.py`, the same function the MCP tool `assess_hoarding_risk` uses, so the skill and
the MCP server can never disagree.

Two ways to call it:

| Call | Where the readings come from | Needs the database? |
|---|---|---|
| `run({"node_code": "SFX-WH-001", "readings": [...]})` | Given in the call (tests, a gRPC batch, a replay) | No |
| `run({"node_code": "SFX-WH-001"})` | Last 15 days of that warehouse in PostgreSQL | Yes |

At least 8 distinct timestamps are required: rolling features need history.

**Example** (the live `--hoarding` simulator stream):

```
verdict SPECULATIVE_HOARDING, severity CRITICAL, price_vs_14d_median_pct 31.8,
days_of_cover 53.3, forecasted_price_change_24h_pct 11.2
evidence: ["Price is +31.8% vs its 14-day median (alert above +25%).",
           "Stock would last 53 days at the current outflow (alert above 45).",
           "Z-score flag: True; IsolationForest flag: True."]
```

The `evidence` sentences are there for explainability: the LLM can quote them to the auditor
instead of inventing a justification.

## 5. Skill 3 — `ZKContractSettlementSkill` (alias `ZKOriginAndQualityCertifierSkill`)

**Problem.** Track 8 ends with "ZK Organic/Acidity Quality Proof → Smart-Contract Instant Producer
Payout". The buyer and the public must trust the lot's origin and quality, but the farmer's identity
and exact measurements must never be written on a public blockchain.

**How it works.**

1. **Commitment** (spec section 4.4):
   `C = SHA-256( node_code | owner_ref | acidity | lot_kg | product | salt )`, with a fresh
   32-byte random salt.
   - *Hiding:* without the salt, nobody can recover the acidity or the owner from C.
   - *Binding:* the farmer cannot later claim other values; they would produce another C.
2. **Public inputs** (safe to publish): product, governorate, quality grade (`EXTRA_VIRGIN` if
   acidity ≤ 0.8%), whether the limit is met, kg sold. Never the owner, never the exact acidity.
3. **Private opening** (salt + private values): kept off-chain. An auditor who receives it calls
   `verify(C, opening)`, which recomputes C and compares in constant time.
4. **Contract call** for `TuniSovereignLedger.anchorZKSettlement(bytes32, governorate, agentThreadId,
   allocatedUnits, maxQuotaUnits)` (spec listing 4): `allocatedUnits` = kg sold to the matched buyers,
   `maxQuotaUnits` = kg registered in the lot.
5. **Quota check before the chain:** the contract `require`s allocated ≤ max. The skill applies the
   same rule first and returns `REJECTED_QUOTA_BREACH`, so the agent re-plans instead of paying for a
   transaction that reverts.

**Example.**

```
status READY_TO_ANCHOR
commitment_hash 0x7f04c26e...  (64 hex characters = one Solidity bytes32)
public_inputs {product: OLIVE_OIL, governorate: Sfax, quality_grade: EXTRA_VIRGIN,
               meets_extra_virgin_limit: true, acidity_limit_pct: 0.8, sold_kg: 2000}
contract_call anchorZKSettlement(0x7f04..., "Sfax", "demo-1", 2000, 2000)
```

**Honest scope.** This is a cryptographic *commitment* (commit-and-reveal), which the spec accepts
("Python ZK Hash Commitments"). It is not a zk-SNARK: the "acidity ≤ 0.8%" claim is computed by the
platform and becomes checkable by an auditor holding the opening. A Circom range proof would let
anyone check it without the opening; that is the upgrade path. Sending the transaction with
Web3.py on Foundry Anvil is week 3: the skill returns a ready call.

## 6. The pipeline (`skills/pipeline.py`) — the agent loop without an LLM

It runs the skills and the MCP business tools in the order of the spec's Figure 2:

| # | Node | Uses | Decides |
|---|---|---|---|
| 1 | Intake & Darja | `DarjaDialectParserSkill` | What the farmer says; stop and ask if the quantity is missing |
| 2 | MCP context | price-policy resource | Max spread, max holding days, reference farm-gate price |
| 3 | ML verification | `TelemetryAnomalySkill` | Is the warehouse hoarding? |
| 4 | Policy gate | rule | Act only on a confirmed `SPECULATIVE_HOARDING`, else stop with the advice |
| 5 | Fair price + buyers | MCP tools | Fair-margin verdict; direct co-op buyers for the lot |
| 6 | ZK prover | `ZKContractSettlementSkill` | Commitment + call; on `REJECTED_QUOTA_BREACH`, **cap the sale and retry** (self-correction loop, max 3 attempts) |
| 7 | Smart contract | prepared call | Ready for Web3.py (week 3) |

The result has the fields of the `AgentLoopExecution` model (`thread_id`, `trigger_source`,
`darja_transcript`, `parsed_intent_json`, `mcp_tools_invoked`, `skills_executed`,
`final_recommendation`, `confidence_score`) plus the step trace, so week 3 can store it as is.

**What changes in week 3.** LangGraph replaces this fixed sequence with a `StateGraph`: an LLM
chooses the next node with conditional edges, state is checkpointed in PostgreSQL, the agent reaches
steps 2 and 5 through the MCP protocol instead of direct imports, and step 7 really sends the
transaction. The skills themselves do not change.

## 7. Run it

From the project root, with `.venv` active:

```cmd
python -m skills.pipeline
python -m skills.pipeline --oversell
python -m skills.pipeline --normal
python -m skills.pipeline --text "البياشة يخزنو الزيت في صفاقس و السوم غالي"
python -m skills.pipeline --node SFX-WH-001
python -m skills.pipeline --json
```

| Option | Shows |
|---|---|
| none | A hoarding case end to end (simulated stream) |
| `--oversell` | The self-correction loop: rejected, capped, ready |
| `--normal` | The policy gate stopping on a normal market |
| `--text "..."` | Your own Darja message |
| `--node SFX-WH-001` | Real readings from PostgreSQL (after the simulator ran) |
| `--json` | The full `AgentLoopExecution`-shaped result |

Expected end of the default run:

```
OK  6. zk_prover (attempt 1)   [ZKContractSettlementSkill]
     READY_TO_ANCHOR: EXTRA_VIRGIN lot, 2000 of 2000 kg: ready for anchorZKSettlement.
Recommendation: Release 2000 kg of OLIVE_OIL from Sfax to direct co-op buyers at an average 15.2 TND/kg ...
```

Tests:

```cmd
python manage.py test skills
```

This runs 28 tests; the 2 database tests are skipped outside `manage.py`.

| Test group | Proves |
|---|---|
| Base | 3 rubric categories, Track 8 aliases, LLM tool schema, invalid input → error not crash |
| Darja | Arabizi, Arabic script, French mix, Tunisian units, dialect place names, missing fields, unknown text, no double-counted keyword |
| Telemetry | Hoarding → CRITICAL with evidence, normal → NORMAL, too few readings refused, database path |
| ZK | bytes32 format, verify / tamper, no private data in public outputs, salt behaviour, Solidity argument order, quota breach, acidity grades |
| Pipeline | 7 steps, self-correction loop, policy gate stop, missing quantity → ask the farmer |
