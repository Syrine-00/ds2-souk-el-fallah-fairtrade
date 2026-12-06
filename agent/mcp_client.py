"""Call the SoukTraceMCP server (week 2) from the agent, through the real MCP protocol.

Each call starts the server as a child process over stdio (exactly like Claude Desktop or the
MCP Inspector would), sends one JSON-RPC request and returns the answer as a Python dict.
The agent nodes are normal (synchronous) functions, so asyncio.run() runs the async MCP client.
"""
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent.parent / "mcp_server" / "souktrace_mcp.py"


def _field(obj, *names):  # SDK 1.x uses camelCase attributes, 2.x snake_case
    return next((getattr(obj, n) for n in names if hasattr(obj, n)), None)


async def _call(kind, name, arguments=None):
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            if kind == "resource":
                result = await session.read_resource(name)
                return json.loads(result.contents[0].text)
            result = await session.call_tool(name, arguments or {})
            text = "\n".join(getattr(c, "text", "") for c in result.content)
            if _field(result, "isError", "is_error"):
                raise RuntimeError(f"MCP tool {name} failed: {text}")
            return _field(result, "structuredContent", "structured_content") or json.loads(text)


def read_resource(uri):
    return asyncio.run(_call("resource", uri))


def call_tool(name, **arguments):
    return asyncio.run(_call("tool", name, {k: v for k, v in arguments.items() if v is not None}))
