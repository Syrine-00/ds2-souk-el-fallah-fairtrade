"""SoukTraceMCP - custom Model Context Protocol server for Track 8 (SoukElFallah-FairTrade).

Exposes the platform to any MCP client (the LangGraph agent in week 3, Claude Desktop,
MCP Inspector...) through ONE standard protocol (JSON-RPC 2.0):

  Resources (read-only context, addressed by URI)
    souktrace://governorate/{governorate}/price-policy   fair-margin rules        (static file)
    souktrace://buyers/{product}                         direct co-op buyers      (static file)
    souktrace://warehouse/{node_code}/status             live stock/price/ML      (PostgreSQL)
    souktrace://anomalies/recent                         anomalies of last 24h    (PostgreSQL)
  Tools (actions / computations the agent can call)
    compute_fair_margin_price   is the retail-to-farm spread fair?
    match_direct_coop_buyers    sell the stock directly to co-op buyers, no middleman
    assess_hoarding_risk        run the week-2 ML detector on a warehouse
  Prompt
    investigate_hoarding        step-by-step investigation template for the agent

Run:  python mcp_server/souktrace_mcp.py                 (stdio, default)
      python mcp_server/souktrace_mcp.py --transport http --port 8765
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Annotated

from pydantic import Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # works from any folder (Claude Desktop starts us elsewhere)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

try:  # MCP Python SDK 1.x, the API used in the DS2 specification
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ResourceError, ToolError
    SDK_V1 = True
except ModuleNotFoundError:  # SDK 2.x renamed FastMCP to MCPServer (same decorators)
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.server.mcpserver.exceptions import ResourceError, ToolError
    SDK_V1 = False

from mcp_server import domain  # noqa: E402

mcp = FastMCP(
    "SoukTraceMCP",
    instructions=(
        "SoukElFallah fair-trade platform (Tunisian olive oil, dates, cereals). "
        "Read warehouse status and price policy resources first, use assess_hoarding_risk to "
        "confirm speculation, then compute_fair_margin_price and match_direct_coop_buyers to act. "
        "Prices are in TND/kg; demo data, not official prices."
    ),
)


class expected_errors:
    """Turn a business error (ValueError: unknown product, unknown warehouse...) into an MCP
    ToolError / ResourceError, so the CLIENT receives the reason and the agent can fix its call.
    Any other exception stays a crash: logged on the server, generic message to the client."""

    def __init__(self, error_class):
        self.error_class = error_class

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and issubclass(exc_type, ValueError):
            raise self.error_class(str(exc)) from exc
        return False


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


async def _db(function_name: str, *args):
    """Run a synchronous Django ORM function from this async server.
    sync_to_async(thread_sensitive=True) = Django's official bridge: every DB call runs in
    one dedicated thread, never inside the event loop (Django forbids that)."""
    from asgiref.sync import sync_to_async

    from mcp_server import platform_data
    return await sync_to_async(getattr(platform_data, function_name), thread_sensitive=True)(*args)


# ============================================================== RESOURCES
@mcp.resource("souktrace://governorate/{governorate}/price-policy", name="governorate_price_policy",
              description="Fair-margin rules for a governorate: max retail spread, max holding days, "
                          "price-spike threshold, reference farm-gate prices.",
              mime_type="application/json")
def governorate_price_policy(governorate: str) -> str:
    with expected_errors(ResourceError):
        return _json(domain.price_policy(governorate))


@mcp.resource("souktrace://buyers/{product}", name="direct_coop_buyers",
              description="Registry of verified direct cooperative buyers for OLIVE_OIL, DATES or CEREALS.",
              mime_type="application/json")
def direct_coop_buyers(product: str) -> str:
    with expected_errors(ResourceError):
        return _json({"product": domain.normalize_product(product), "buyers": domain.buyers_for(product)})


@mcp.resource("souktrace://warehouse/{node_code}/status", name="warehouse_status",
              description="Live status of a warehouse (e.g. SFX-WH-001): stock, price, acidity, "
                          "price vs 14-day median, days of stock cover, latest anomaly.",
              mime_type="application/json")
async def warehouse_status(node_code: str) -> str:
    with expected_errors(ResourceError):
        return _json(await _db("warehouse_status", node_code))


@mcp.resource("souktrace://anomalies/recent", name="recent_anomalies",
              description="Anomaly / forecast events detected in the last 24 hours, all warehouses.",
              mime_type="application/json")
async def recent_anomalies() -> str:
    return _json(await _db("recent_anomalies", 24))


# ============================================================== TOOLS
@mcp.tool(description="Check whether a retail price respects the fair-margin rule (spread <= 35% over "
                      "farm gate). For olive oil, give the acidity to apply the quality grade.")
def compute_fair_margin_price(
    product: Annotated[str, Field(description="OLIVE_OIL, DATES or CEREALS")],
    governorate: Annotated[str, Field(description="Governorate of the warehouse, e.g. Sfax")],
    farm_gate_price: Annotated[float, Field(gt=0, description="Price paid to the farmer, TND/kg")],
    retail_price: Annotated[float, Field(gt=0, description="Market / retail price, TND/kg")],
    acidity_pct: Annotated[float | None, Field(ge=0, description="Olive-oil free acidity in %")] = None,
) -> domain.FairPriceResult:
    with expected_errors(ToolError):
        return domain.compute_fair_margin_price(product, governorate, farm_gate_price, retail_price, acidity_pct)


@mcp.tool(description="Find direct cooperative buyers for a quantity of product and split the quantity "
                      "between the best ones (ranked by price 50%, distance 30%, capacity 20%).")
def match_direct_coop_buyers(
    product: Annotated[str, Field(description="OLIVE_OIL, DATES or CEREALS")],
    quantity_kg: Annotated[float, Field(gt=0, description="Quantity to sell, kg")],
    governorate: Annotated[str, Field(description="Seller's governorate, e.g. Sfax")],
    min_price_tnd_kg: Annotated[float | None, Field(gt=0, description="Ignore buyers paying less")] = None,
    required_certification: Annotated[str | None, Field(description="e.g. ORGANIC, EXTRA_VIRGIN")] = None,
    max_buyers: Annotated[int, Field(ge=1, le=10, description="Max number of buyers")] = 3,
) -> domain.BuyerMatchResult:
    with expected_errors(ToolError):
        return domain.match_direct_coop_buyers(product, quantity_kg, governorate, min_price_tnd_kg,
                                               required_certification, max_buyers)


@mcp.tool(description="Run the ML anomaly detector (Rolling Z-Score + IsolationForest + spec rule) on a "
                      "warehouse's latest telemetry. Read-only: returns a verdict, stores nothing.")
async def assess_hoarding_risk(
    node_code: Annotated[str, Field(description="Warehouse code, e.g. SFX-WH-001")],
) -> dict:
    with expected_errors(ToolError):
        return await _db("assess_hoarding_risk", node_code)


# ============================================================== PROMPT
@mcp.prompt(description="Investigation plan for a suspected hoarding case in one warehouse.")
def investigate_hoarding(node_code: str) -> str:
    return (
        f"Investigate possible speculative hoarding in warehouse {node_code}.\n"
        f"1. Read souktrace://warehouse/{node_code}/status (stock, price, days of cover).\n"
        "2. Read souktrace://governorate/<its governorate>/price-policy.\n"
        f"3. Call assess_hoarding_risk(node_code='{node_code}').\n"
        "4. If the verdict is SPECULATIVE_HOARDING: call compute_fair_margin_price with the reference "
        "farm-gate price and the current price, then match_direct_coop_buyers for the retained stock.\n"
        "5. Answer with: verdict, evidence (numbers), fair price, proposed buyers. Never reveal personal data."
    )


# ============================================================== ENTRY POINT
def main():
    parser = argparse.ArgumentParser(description="SoukTraceMCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default=os.getenv("MCP_TRANSPORT", "stdio"))
    parser.add_argument("--host", default=os.getenv("MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MCP_PORT", "8765")))
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run()  # the client starts this process and talks through stdin/stdout
    elif SDK_V1:  # SDK 1.x: host/port are server settings
        mcp.settings.host, mcp.settings.port = args.host, args.port
        mcp.run(transport="streamable-http")
    else:  # SDK 2.x: host/port are run() options
        mcp.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
