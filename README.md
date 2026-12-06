# SoukElFallah-FairTrade — DS2 2026-2027, Track 8

Anti-speculation and price-stabilisation network for olive oil, dates and cereals
(Sfax, Kebili, Béja), built on the TuniSovereign-AI Django 6 multi-protocol architecture.

## Week 1 — Multi-protocol foundation (done)

| Layer | What | Where |
|---|---|---|
| Models | `StakeholderUser` (4 roles), `CooperativeUnit`, `ResourceNodePlot` (warehouse), `TelemetryReading`, `AnomalyAndForecastEvent`, `AgentLoopExecution`, `OnChainZKReceipt` | `core/models.py` |
| Auth | JWT register / login / refresh, role + governorate + wallet inside the token, role cannot be self-assigned | `core/api_rest.py` |
| RBAC | `IsCoopMember`, `IsRegionalAuditor`, `IsNationalAdmin` | `core/api_rest.py` |
| REST | `/api/v1/cooperatives/`, `/telemetry/`, `/anomalies/`, `/zk-receipts/` (filtering + pagination) | `core/api_rest.py`, `config/urls.py` |
| GraphQL | `/graphql/` cooperative → nodes → readings / anomalies, DataLoader for `latestAnomaly` | `core/schema_graphql.py` |
| gRPC | `StreamTelemetry` client-streaming, HMAC-SHA256 signed packets | `protos/tunisovereign.proto`, `grpc_server.py`, `signing.py` |
| Simulator | Warehouse weight / acidity / humidity / temperature / price, `--hoarding` injects a speculation episode | `simulator/tunisian_simulator.py` |

## Week 2 (part 1) — ML anomaly detection & forecasting (`ml/` app)

| File | Role |
|---|---|
| `ml/dataset.py` | Labeled synthetic history: 3 warehouses × 90 days, hourly, seed 42. Injected episodes: hoarding, quality drift (must alert) and market shock, sensor glitch (must NOT alert) |
| `ml/features.py` | Past-only features: price vs 14-day median, rolling z-scores, stock outflow, **days of cover** |
| `ml/detectors.py` | Rolling Z-Score + IsolationForest (novelty detection on a clean reference period) + decision layer (spec rule: cover > 45 days AND price > +25%) |
| `ml/forecast.py` | 24h price-change forecast (damped linear trend) |
| `ml/evaluate.py` | Time split (fit 0-40 / validation 40-60 / test 60-90 days), Precision / Recall / F1, episode metrics |
| `ml/service.py`, `ml/signals.py` | Django side: readings -> detector -> `AnomalyAndForecastEvent` |
| `core/signals.py` | `telemetry_batch_ingested`, sent once per gRPC stream (and per REST reading) |

Test-set results (`reports/ml_evaluation.md`): combined detector **precision 0.98, recall 0.95, F1 0.97**, 6/6 episodes caught, 0% false alarms on market shocks and glitches.

```bash
python manage.py train_detector        # fits and saves ml/artifacts/hoarding_detector.joblib
python manage.py evaluate_detector     # writes reports/ml_evaluation.md, .json and the PNG chart
python manage.py detect_anomalies --node SFX-WH-001
```

Live demo: start `python grpc_server.py`, then
`python simulator/tunisian_simulator.py --node KBL-WH-001` (normal: `anomaly triggered: False`) and
`python simulator/tunisian_simulator.py --hoarding` (prints `anomaly triggered: True`; the event is in
`GET /api/v1/anomalies/` and in GraphQL `latestAnomaly`).

## Week 2 (part 2) — Custom MCP server SoukTraceMCP (`mcp_server/`)

4 resources (price policy, buyers registry, live warehouse status, recent anomalies),
3 tools (`compute_fair_margin_price`, `match_direct_coop_buyers`, `assess_hoarding_risk`) and
1 prompt, over stdio or HTTP. Full guide: **[mcp_server/README.md](mcp_server/README.md)**.

```bash
python mcp_server/client_demo.py --no-db   # works without the database
python mcp_server/client_demo.py           # everything (PostgreSQL running + seeded)
```

## Week 2 (part 3) — Agent skills (`skills/`)

3 unit-tested skills on a shared `BaseAgentSkill` class (Pydantic v2 input/output, LLM tool schema):
`DarjaDialectParserSkill` (Darja / NLP), `TelemetryAnomalySkill` = `SpeculativeHoardingDetectorSkill`
(domain analysis, uses the ML module), `ZKContractSettlementSkill` = `ZKOriginAndQualityCertifierSkill`
(SHA-256 commitment + `anchorZKSettlement` call). `skills/pipeline.py` chains them like the week-3
agent loop, with a self-correction step. Full guide: **[skills/README.md](skills/README.md)**.

```bash
python -m skills.pipeline              # hoarding case, 7 steps
python -m skills.pipeline --oversell   # self-correction loop
```

## Week 3 (part B) — Smart contract on Foundry Anvil (`contracts/`, `blockchain/`)

`contracts/TuniSovereignLedger.sol` anchors a settlement: the week-2 ZK commitment (bytes32), the
governorate, the agent thread id, kg sold to co-op buyers, kg registered in the lot and the producer
payout (millimes). Two `require` rules: **sold ≤ lot** ("Quota breach rejected by smart contract") and
**one settlement per commitment** ("Commitment already anchored"). `blockchain/ledger.py` compiles it
(py-solc-x, solc 0.8.20), deploys it, sends transactions with Web3.py and reads them back to verify.

```bash
docker compose up -d anvil             # local Ethereum chain on :8545 (memory only)
python manage.py deploy_contract       # -> blockchain/deployment.json (redeployed automatically if Anvil restarts)
python manage.py demo_ledger           # valid -> ANCHORED, quota breach -> REVERTED, duplicate -> REVERTED
```

## Week 3 (part A) — LangGraph agent loop (`agent/`)

A cyclic `StateGraph` (`agent/graph.py`), state checkpointed in PostgreSQL (`PostgresSaver`):

```
intake ──(info missing)──────────────────────────────────────────────┐
  │ Darja skill + LLM (Ollama or Groq) reads the message                       │
mcp_context            MCP resource souktrace://governorate/<g>/price-policy
ml_verification        TelemetryAnomalySkill (IsolationForest + Z-score + rule)
  │ policy gate: not SPECULATIVE_HOARDING ──────────────────────────► explain ─► record ─► END
fair_price_and_buyers  MCP tools compute_fair_margin_price + match_direct_coop_buyers   ▲
zk_prover ◄─┐          ZKContractSettlementSkill; quota breach -> cap the sale, retry  │
  │ └───────┘ (max 3)                                                                   │
human_approval         interrupt(): waits for a REGIONAL_AUDITOR / NATIONAL_ADMIN ── reject ┤
smart_contract         anchorZKSettlement via Web3.py, read back + verify ──────────────────┘
```

`record` saves every run in `AgentLoopExecution` (thread id, trigger, transcript, intent, MCP calls,
skills, recommendation, confidence) and, when a transaction was mined, `OnChainZKReceipt`
(commitment, public inputs, tx hash, block, network, verified).

LLM (`agent/llm.py`): **Ollama** (local, `LLM_PROVIDER=ollama`, model `llama3.2:3b`) or **Groq**
(cloud, `LLM_PROVIDER=groq` + `GROQ_API_KEY`). It is called in every run: `intake` extracts product,
quantity, governorate and acidity from the Darja message (when a warehouse is known, its stored product and
governorate win over the LLM), `explain` writes the decision for the farmer
in French + Darja. Prices, verdicts and transactions never depend on it; if it fails, the error is
shown in the trace and the explanation (never replaced by a fake answer).

```bash
ollama pull llama3.2:3b
python manage.py check_llm             # one real call to the configured LLM
```

Triggers:

| Trigger | How |
|---|---|
| REST (Darja text) | `POST /api/v1/darja-intent/` (alias `/api/v1/agent/darja-intent/`) `{"message": "...", "node_code": "SFX-WH-001"}` |
| gRPC alert | an anomaly in `StreamTelemetry` starts the agent in the background; `IngestAck.agent_thread_id` returns its id |
| Terminal | `python manage.py run_agent --node SFX-WH-001 [--message "..."] [--oversell]` |
| Approval | `POST /api/v1/agent/runs/<thread_id>/decision/` `{"approved": true}` (auditor / admin only) or `run_agent --resume <id> --approve` |
| Status | `GET /api/v1/agent/runs/<thread_id>/` or `run_agent --show <id>` |

End-to-end demo (PostgreSQL + Anvil running, seed + train done):

```bash
python grpc_server.py                                   # terminal 1
python simulator/tunisian_simulator.py --hoarding       # terminal 2 -> "Agent started, thread_id: souk-..."
python manage.py run_agent --show souk-...              # WAITING_APPROVAL + approval request
python manage.py run_agent --resume souk-... --approve --by auditor_sfax   # ANCHORED in block N
python manage.py run_agent --node SFX-WH-001 --oversell # self-correction: zk_prover attempt 1 rejected, attempt 2 ok
```

`run_agent --show` says `RUNNING` while Ollama is still working (1-3 minutes on a laptop CPU): run it again.
The `thread_id` is printed by the simulator; the run lives in PostgreSQL, so the approval can come from
another terminal, after a restart of the gRPC server.

Running the simulator **again on the same warehouse**:

- **Replay protection** (`grpc_server.py`): a warehouse scale only moves forward in time, so packets not newer
  than the warehouse's last stored reading are rejected (`replayed` in the server log, `Accepted: 10 of 250`
  in the simulator). Without it, two runs over the same 8 hours would mix two stock curves and hide the hoarding.
- **One alert per episode** (`ml/service.py`): the same alert on the same warehouse within 6 hours is the same
  episode (no new event, no second agent run) **while the episode is open** (agent running or waiting for the
  auditor). Once the agent has anchored the settlement (`is_dispatch_active=True`), hoarding seen again is a
  new episode: new event, new agent run.

Other warehouses: `--node BJA-WH-001` (cereals, Beja), `--node KBL-WH-001` (dates, Kebili). Without
`--hoarding` the stream is normal and creates no alert.

Privacy, honestly: the "ZK" step is a **salted SHA-256 commitment** (commit-and-reveal), not a zero-knowledge
proof (no zk-SNARK circuit). Only the hash and non-sensitive public inputs go on-chain; the salt, owner and
exact acidity stay off-chain for the auditor, who can re-open the commitment.

Tests: `python manage.py test agent blockchain` (chain tests are skipped when Anvil is not running).

## Run

```bash
cp .env.exemple .env                 # then fill in the values
docker compose up -d                 # PostgreSQL 16 + Redis 7 + Anvil (week 3)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python manage.py migrate
python manage.py seed                # demo users (1 per role), 3 coops, nodes SFX-WH-001 / KBL-WH-001 / BJA-WH-001
python manage.py train_detector      # ML model (week 2)
python manage.py deploy_contract     # smart contract on Anvil (week 3)
python manage.py test core ml mcp_server skills agent blockchain   # unit tests
python manage.py runserver           # REST + GraphQL on :8000
```

In two more terminals, from the project root:

```bash
python grpc_server.py                              # gRPC on :50051
python simulator/tunisian_simulator.py --hoarding  # streams 250 signed packets
```

Demo accounts created by `seed`: `farmer_sfax`, `auditor_sfax`, `admin_national`, `agent_service`
(password = `SEED_PASSWORD` in `.env`).

## Quick checks

```bash
# login -> JWT
curl -X POST localhost:8000/api/auth/login/ -H "Content-Type: application/json" \
     -d '{"username":"auditor_sfax","password":"SoukDemo2026!"}'

# readings received over gRPC
curl localhost:8000/api/v1/telemetry/?metric_type=PRICE -H "Authorization: Bearer <access>"
```

GraphQL (open http://localhost:8000/graphql/):

```graphql
{ cooperatives { name governorate nodes { nodeCode latestAnomaly { severity } } } }
```

## Regenerating the gRPC stubs

```bash
python -m grpc_tools.protoc -I protos --python_out=. --grpc_python_out=. protos/tunisovereign.proto
```
