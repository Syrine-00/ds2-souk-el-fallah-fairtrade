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

## Run

```bash
cp .env.exemple .env                 # then fill in the values
docker compose up -d                 # PostgreSQL 16 + Redis 7
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python manage.py migrate
python manage.py seed                # demo users (1 per role), 3 coops, nodes SFX-WH-001 / KBL-WH-001 / BJA-WH-001
python manage.py train_detector      # ML model (week 2)
python manage.py test core ml mcp_server skills   # unit tests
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
