"""Demo MCP client: starts SoukTraceMCP over stdio (like Claude Desktop or the week-3 agent would)
and exercises every resource, tool and prompt. No Node.js needed.

    python mcp_server/client_demo.py                    # everything (database parts need PostgreSQL)
    python mcp_server/client_demo.py --node KBL-WH-001  # another warehouse
    python mcp_server/client_demo.py --no-db            # only the parts that need no database
    python mcp_server/client_demo.py --url http://127.0.0.1:8765/mcp   # server already running in HTTP mode
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent / "souktrace_mcp.py"


def _field(obj, *names):
    """SDK 1.x uses camelCase attributes (isError), 2.x may use snake_case: accept both."""
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def show(title, payload):
    print(f"\n=== {title}")
    print(payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2))


def text_of(result):
    contents = _field(result, "contents", "content") or []
    return "\n".join(getattr(c, "text", "") for c in contents)


async def call(session, name, args):
    result = await session.call_tool(name, args)
    if _field(result, "isError", "is_error"):
        return f"ERROR: {text_of(result)}"
    structured = _field(result, "structuredContent", "structured_content")
    if structured:
        return structured
    try:
        return json.loads(text_of(result))
    except ValueError:
        return text_of(result)


async def read(session, uri):
    try:
        return json.loads(text_of(await session.read_resource(uri)))
    except Exception as exc:  # e.g. database not running
        return f"ERROR: {exc}"


def open_transport(url):
    """stdio: start the server ourselves. HTTP: connect to a server that is already running."""
    if not url:
        return stdio_client(StdioServerParameters(command=sys.executable, args=[str(SERVER)]))
    try:
        from mcp.client.streamable_http import streamable_http_client as http_client  # SDK 2.x
    except ImportError:
        from mcp.client.streamable_http import streamablehttp_client as http_client   # SDK 1.x
    return http_client(url)


async def main(node, use_db, url=None):
    async with open_transport(url) as streams:
        read_stream, write_stream = streams[0], streams[1]
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tools = await session.list_tools()
            templates = await session.list_resource_templates()
            resources = await session.list_resources()
            prompts = await session.list_prompts()
            show("Capabilities", {
                "tools": [t.name for t in tools.tools],
                "resource_templates": [_field(t, "uriTemplate", "uri_template") for t in
                                       _field(templates, "resourceTemplates", "resource_templates")],
                "resources": [str(r.uri) for r in resources.resources],
                "prompts": [p.name for p in prompts.prompts],
            })

            show("Resource souktrace://governorate/Sfax/price-policy",
                 await read(session, "souktrace://governorate/Sfax/price-policy"))
            show("Resource souktrace://buyers/OLIVE_OIL", await read(session, "souktrace://buyers/OLIVE_OIL"))
            show("Tool compute_fair_margin_price (hoarding price 23.8 TND/kg)",
                 await call(session, "compute_fair_margin_price", {
                     "product": "OLIVE_OIL", "governorate": "Sfax", "farm_gate_price": 14.0,
                     "retail_price": 23.8, "acidity_pct": 0.6}))
            show("Tool match_direct_coop_buyers (50 t of olive oil from Sfax)",
                 await call(session, "match_direct_coop_buyers", {
                     "product": "OLIVE_OIL", "quantity_kg": 50000, "governorate": "Sfax"}))
            prompt = await session.get_prompt("investigate_hoarding", {"node_code": node})
            show("Prompt investigate_hoarding", prompt.messages[0].content.text)

            if use_db:
                show(f"Resource souktrace://warehouse/{node}/status",
                     await read(session, f"souktrace://warehouse/{node}/status"))
                show("Resource souktrace://anomalies/recent", await read(session, "souktrace://anomalies/recent"))
                show(f"Tool assess_hoarding_risk({node})",
                     await call(session, "assess_hoarding_risk", {"node_code": node}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", default="SFX-WH-001")
    parser.add_argument("--no-db", action="store_true", help="skip the parts that need PostgreSQL")
    parser.add_argument("--url", help="connect to an HTTP server instead, e.g. http://127.0.0.1:8765/mcp")
    args = parser.parse_args()
    asyncio.run(main(args.node, not args.no_db, args.url))
