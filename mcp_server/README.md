# SoukTraceMCP — custom MCP server (Track 8, Week 2)

SoukTraceMCP exposes the SoukElFallah fair-trade platform to AI agents through the
**Model Context Protocol (MCP)**. Any MCP client can use it: the LangGraph agent we build
in week 3, Claude Desktop, MCP Inspector, or the demo client in this folder.

- [1. What it does](#1-what-it-does)
- [2. Why MCP](#2-why-mcp)
- [3. Architecture](#3-architecture)
- [4. Requirements](#4-requirements)
- [5. Installation](#5-installation)
- [6. Configuration](#6-configuration)
- [7. Running the server](#7-running-the-server)
- [8. Testing](#8-testing)
- [9. Connecting other MCP clients](#9-connecting-other-mcp-clients)
- [10. Using it from another computer](#10-using-it-from-another-computer)
- [11. Design decisions](#11-design-decisions)
- [12. Troubleshooting](#12-troubleshooting)

---

## 1. What it does

### Resources — read-only context, addressed by a URI

| URI | Content | Source | Needs the database? |
|---|---|---|---|
| `souktrace://governorate/{governorate}/price-policy` | Fair-margin rules: max retail spread (35%), max holding days (45), price-spike threshold (25%), reference farm-gate prices | `data/price_policy.json` | No |
| `souktrace://buyers/{product}` | Registry of direct cooperative buyers for `OLIVE_OIL`, `DATES` or `CEREALS` | `data/buyers.json` | No |
| `souktrace://warehouse/{node_code}/status` | Live warehouse status: stock, price, acidity, price vs 14-day median, days of stock cover, latest anomaly | PostgreSQL + `ml/` features | Yes |
| `souktrace://anomalies/recent` | Anomaly / forecast events of the last 24 hours, all warehouses | PostgreSQL | Yes |

### Tools — actions or computations the agent can call

| Tool | Input | Output | Needs the database? |
|---|---|---|---|
| `compute_fair_margin_price` | product, governorate, farm-gate price, retail price, optional olive-oil acidity | Verdict `FAIR` / `EXCESSIVE_MARGIN` / `FARMER_UNDERPAID`, fair retail ceiling, farmer share, quality grade, explanation | No |
| `match_direct_coop_buyers` | product, quantity (kg), seller governorate, optional min price / certification | Best buyers (ranked 50% price, 30% distance, 20% capacity) and how much to sell to each | No |
| `assess_hoarding_risk` | warehouse code | Week-2 ML verdict (Z-Score + IsolationForest + spec rule), evidence, 24h price forecast, recommendation. Read-only | Yes |

### Prompt

| Prompt | Purpose |
|---|---|
| `investigate_hoarding(node_code)` | Step-by-step investigation plan the agent can follow |

> Prices, buyers and policies in `data/` are **illustrative demo values**, not official
> Tunisian data. Buyer names are invented and marked "(démo)".

## 2. Why MCP

Without MCP, every agent or AI app would need custom code to call our database, our ML
model and our business rules. MCP is a **standard contract** (JSON-RPC 2.0), comparable to
what REST is for web apps:

- **Discovery:** a client asks the server for its tools, resources and prompts (`list_tools`...).
  Each tool publishes a JSON schema of its inputs and outputs, so an LLM knows how to call it.
- **Separation:** the agent decides *what* to do. The server decides *how* it is done, safely
  and deterministically. The LLM never computes a price or touches SQL itself.
- **Reuse:** the same server works unchanged with LangGraph (week 3), Claude Desktop or
  MCP Inspector.

**Resource vs Tool.** A resource is *data to read* (like a GET), identified by a URI and with
no side effects. A tool is a *function to call* with typed arguments: a computation or an
action.

## 3. Architecture

```
 MCP client (LangGraph agent, Claude Desktop, Inspector, client_demo.py)
        │  JSON-RPC 2.0 over stdio (local) or Streamable HTTP (network)
        ▼
 souktrace_mcp.py      ← MCP layer: declares resources / tools / prompt, turns errors into MCP errors
   │            │
   │            └──► platform_data.py ← Django ORM (read-only) + ml/ detector
   │                       │              called through sync_to_async (the ORM is synchronous)
   ▼                       ▼
 domain.py             PostgreSQL (TelemetryReading, AnomalyAndForecastEvent...)
 pure business logic (fair price, buyer matching, quality grades) + data/*.json
```

| File | Role |
|---|---|
| `souktrace_mcp.py` | The server. Entry point. |
| `domain.py` | Business rules, pure Python, Pydantic v2 output models. |
| `platform_data.py` | Database reads. Django starts lazily, only on the first database call. |
| `data/price_policy.json`, `data/buyers.json` | Editable reference data. |
| `client_demo.py` | Demo client: calls every capability, no Node.js needed. |
| `tests/` | Unit tests, protocol tests over real stdio, and database tests. |

## 4. Requirements

| Software | Version | Why |
|---|---|---|
| Python | 3.12 or newer (Django 6 requirement) | Runs everything |
| The project's `requirements.txt` | includes `mcp==2.3.0` | MCP SDK |
| Docker Desktop + the project's PostgreSQL | as in the main README | **Only** for the 2 database resources and `assess_hoarding_risk` |
| Node.js 18+ | optional | Only for MCP Inspector (graphical tester) |

The policy and buyers resources and the first 2 tools work **without** a database.

## 5. Installation

From the project root (the folder that contains `manage.py`).

**Windows (cmd):**
```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To use the database parts, also follow the main README once:
```cmd
copy .env.exemple .env          (macOS/Linux: cp .env.exemple .env), then fill it in
docker compose up -d
python manage.py migrate
python manage.py seed
python manage.py train_detector
python grpc_server.py           (in another terminal)
python simulator\tunisian_simulator.py --hoarding
```
The last two commands give the warehouses some telemetry to show.

## 6. Configuration

Everything is read from the project's `.env`. The server finds it by **its own location**,
not by the folder you launch it from, so it also works when Claude Desktop starts it.

| Variable | Default | Used for |
|---|---|---|
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST`, `POSTGRES_PORT` | — | Database resources and tools (same values as Django) |
| `DJANGO_SECRET_KEY` | — | Starting Django |
| `MCP_HOST` | `127.0.0.1` | HTTP mode only. `0.0.0.0` = reachable from other computers |
| `MCP_PORT` | `8765` | HTTP mode only |
| `MCP_TRANSPORT` | `stdio` | Default transport if `--transport` is not given |

To change prices, thresholds or buyers, edit `data/price_policy.json` or `data/buyers.json`
and restart the server. No code changes needed.

## 7. Running the server

There are two transports:

| Mode | Command | When |
|---|---|---|
| **stdio** (default) | `python mcp_server/souktrace_mcp.py` | The client starts the server itself and talks through stdin/stdout. Used by Claude Desktop, Inspector, `client_demo.py`, and the agent on the same computer. |
| **HTTP** (Streamable HTTP) | `python mcp_server/souktrace_mcp.py --transport http --port 8765` | The server runs on its own and clients connect to `http://<host>:8765/mcp`. Used for a separate service or another computer. |

In stdio mode, launching the server by hand shows **nothing and waits**. That's normal: it
waits for a client on stdin. Stop it with Ctrl+C. To *see* it work, use the demo client below.

Always run commands **from the project root** with the virtual environment activated
(`.venv\Scripts\activate`). On Windows use `\` in paths
(`python mcp_server\souktrace_mcp.py`). Both slash styles work in Python.

## 8. Testing

### 8.1 Demo client (quickest, no Node.js)

```cmd
python mcp_server\client_demo.py --no-db
python mcp_server\client_demo.py
python mcp_server\client_demo.py --node KBL-WH-001
```
- `--no-db`: only the parts that need no database. Works on any computer.
- No option: everything, which needs PostgreSQL running and seeded.
- `--node KBL-WH-001`: another warehouse.

It starts the server over stdio, lists the capabilities, reads the resources, and calls
every tool and the prompt. Expected excerpt:
```
=== Tool compute_fair_margin_price (hoarding price 23.8 TND/kg)
{ "verdict": "EXCESSIVE_MARGIN", "fair_retail_ceiling_tnd_kg": 18.9, "retail_spread_pct": 70.0, ... }
=== Tool assess_hoarding_risk(SFX-WH-001)
{ "verdict": "SPECULATIVE_HOARDING", "severity": "CRITICAL", "days_of_cover": 53.0, ... }
```
`assess_hoarding_risk` says `CRITICAL` only after the simulator has streamed `--hoarding` data.

In HTTP mode, start the server in one terminal and connect from another:
```cmd
python mcp_server\souktrace_mcp.py --transport http --port 8765
python mcp_server\client_demo.py --url http://127.0.0.1:8765/mcp
```

### 8.2 Automated tests

```cmd
python manage.py test mcp_server
```
This runs all 17 tests: business rules, protocol over real stdio, and database parts.
Without Django or PostgreSQL, run only the business-rule and protocol tests:
```cmd
python -m unittest discover -s mcp_server/tests -t .
```

| Test file | What it proves |
|---|---|
| `test_domain.py` | Fair-price verdicts, acidity grades, buyer ranking, capacity split, filters |
| `test_server_stdio.py` | The real server starts as a subprocess and exposes 4 resources / 3 tools / 1 prompt; calls work; a business error (`Unknown product`) reaches the client |
| `test_platform_django.py` | On a hoarding stream: status shows price above +25% and cover above 45 days, `assess_hoarding_risk` is CRITICAL and stores nothing, **no personal data** (username, wallet) is exposed |

## 9. Connecting other MCP clients

In every example, replace `<PROJECT>` with the **absolute** path of the project folder.
Use the Python **of the virtual environment**, otherwise the libraries are not found.

### 9.1 MCP Inspector (official graphical tester, needs Node.js)

**Windows:**
```cmd
npx @modelcontextprotocol/inspector <PROJECT>\.venv\Scripts\python.exe <PROJECT>\mcp_server\souktrace_mcp.py
```
**macOS / Linux:**
```bash
npx @modelcontextprotocol/inspector <PROJECT>/.venv/bin/python <PROJECT>/mcp_server/souktrace_mcp.py
```
A browser page opens. Click **Connect**, then use the **Resources**, **Tools** and
**Prompts** tabs. For HTTP mode, choose transport "Streamable HTTP" and the URL
`http://127.0.0.1:8765/mcp`.

### 9.2 Claude Desktop

Open the configuration file:
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`
- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`

Add this (in JSON, Windows backslashes are written twice):
```json
{
  "mcpServers": {
    "souktrace": {
      "command": "C:\\Users\\<you>\\Desktop\\<PROJECT>\\.venv\\Scripts\\python.exe",
      "args": ["C:\\Users\\<you>\\Desktop\\<PROJECT>\\mcp_server\\souktrace_mcp.py"]
    }
  }
}
```
On macOS, use `"/Users/<you>/<PROJECT>/.venv/bin/python"` and the matching script path.
Restart Claude Desktop. "souktrace" then appears in the tools menu. Folder names with
spaces (e.g. `ds2 bayouthi`) are fine here.

### 9.3 The LangGraph agent (week 3, preview)

The agent will connect with `langchain-mcp-adapters` and receive the 3 tools as LangChain
tools automatically, e.g. with stdio:
`{"souktrace": {"command": sys.executable, "args": ["mcp_server/souktrace_mcp.py"], "transport": "stdio"}}`.

## 10. Using it from another computer

1. On the computer that runs the server, set `MCP_HOST=0.0.0.0` in `.env`, then:
   ```cmd
   python mcp_server\souktrace_mcp.py --transport http
   ```
2. Find that computer's IP address (`ipconfig` on Windows, `ip a` on Linux), for example `192.168.1.20`.
3. Allow port 8765 in its firewall (Windows asks the first time: accept for **private** networks).
4. On the other computer, which only needs Python and `pip install mcp==2.3.0`, connect:
   ```cmd
   python mcp_server\client_demo.py --url http://192.168.1.20:8765/mcp
   ```
   or point MCP Inspector to that URL.

There is no authentication in this demo, so only open it on a trusted local network.

## 11. Design decisions

| Decision | Why | Alternative rejected |
|---|---|---|
| Business logic in `domain.py`, separate from the MCP layer | Unit-testable without MCP or a database; reusable by the agent's skills | Logic inside the decorated functions: untestable without a client |
| Pydantic v2 return models | The server publishes the output schema; the client receives validated, typed data | Free-form dicts: the agent has to guess field names |
| Database via Django ORM + `sync_to_async(thread_sensitive=True)` | Reuses our models and ML code. The ORM is synchronous and Django forbids it inside an event loop; this is Django's official bridge | Calling the REST API with a JWT: needs `runserver` running and adds token handling for read-only data. Raw SQL: duplicates the models |
| Lazy Django start-up | The server and its 2 pure tools work even when PostgreSQL is down | `django.setup()` at import: one database problem breaks everything |
| Business errors → `ToolError` / `ResourceError` | The client receives the reason ("Unknown product 'BANANAS'") and the agent can fix its call. Real crashes stay hidden from the client | Generic errors: the agent cannot self-correct |
| `assess_hoarding_risk` is read-only | An agent may call a tool many times; reading must not create duplicate events. Storing events stays in the ingestion pipeline | Creating events from the tool |
| No personal data in outputs | Warehouse and cooperative data only, never the owner's name, e-mail or wallet. Prepares the ZK privacy layer (week 3) | Exposing the full model |
| stdio by default, HTTP as an option | stdio needs no port and no network; HTTP lets other machines or services connect | HTTP only: firewall and port issues on every machine |
| Paths computed from the file's location | Works from any folder, on any computer | Relative paths: break when Claude Desktop starts the server |

**SDK version note.** The DS2 specification uses `from mcp.server.fastmcp import FastMCP`
(MCP Python SDK **1.x**). SDK **2.x** renamed `FastMCP` to `MCPServer`, with the same
decorators. `souktrace_mcp.py` tries the 1.x import first and falls back to 2.x, so it
runs with both. `requirements.txt` pins **2.3.0**, the version this server was tested with.

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'mcp'` (or `django`, `pandas`) | The virtual environment is not active, or the client uses the system Python. Activate `.venv`; in Claude Desktop / Inspector use the full path to `.venv\Scripts\python.exe`. |
| The server "does nothing" when started | Normal in stdio mode: it waits for a client. Use `client_demo.py`. |
| Database resources fail with `password authentication failed` / `connection refused` | PostgreSQL is not running or `.env` is wrong: `docker compose ps`, then check `POSTGRES_PORT` (see the main README). The pure resources and tools still work. |
| `Unknown warehouse 'X'. Known warehouses: ...` | Wrong code, or `python manage.py seed` was not run. |
| `assess_hoarding_risk` returns `NO_DATA` | No telemetry yet: run `grpc_server.py` and the simulator. |
| First database call is slow (a few seconds) | No trained model yet, so it is trained once automatically. Run `python manage.py train_detector` beforehand. |
| Claude Desktop shows the server as failed | Use absolute paths and double backslashes in the JSON. Its log is usually in `%APPDATA%\Claude\logs\mcp-server-souktrace.log`. |
| HTTP: other computer cannot connect | `MCP_HOST=0.0.0.0`, firewall rule for port 8765, same network, URL ending in `/mcp`. |
| Strange characters break stdio | Nothing may `print()` to stdout inside the server in stdio mode (stdout carries the protocol). Logs go to stderr. |
