"""End-to-end protocol test: start the real server as a subprocess over stdio (exactly like an
MCP client does) and check its capabilities and the database-free tools."""
import asyncio
import json
import sys
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent.parent / "souktrace_mcp.py"


def _field(obj, *names):
    return next((getattr(obj, n) for n in names if hasattr(obj, n)), None)


async def _session_run(check):
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            return await check(session)


class ServerOverStdioTests(unittest.TestCase):
    def run_async(self, check):
        return asyncio.run(_session_run(check))

    def test_exposes_at_least_2_resources_and_2_tools(self):
        async def check(s):
            tools = {t.name for t in (await s.list_tools()).tools}
            templates = await s.list_resource_templates()
            uris = {_field(t, "uriTemplate", "uri_template") for t in _field(templates, "resourceTemplates", "resource_templates")}
            uris |= {str(r.uri) for r in (await s.list_resources()).resources}
            prompts = {p.name for p in (await s.list_prompts()).prompts}
            return tools, uris, prompts
        tools, uris, prompts = self.run_async(check)
        self.assertEqual(tools, {"compute_fair_margin_price", "match_direct_coop_buyers", "assess_hoarding_risk"})
        self.assertEqual(len(uris), 4)
        self.assertIn("investigate_hoarding", prompts)

    def test_read_policy_resource_and_call_tool(self):
        async def check(s):
            res = await s.read_resource("souktrace://governorate/Sfax/price-policy")
            policy = json.loads(res.contents[0].text)
            out = await s.call_tool("compute_fair_margin_price", {"product": "OLIVE_OIL", "governorate": "Sfax",
                                                                  "farm_gate_price": 14, "retail_price": 23.8})
            return policy, json.loads(out.content[0].text)
        policy, fair = self.run_async(check)
        self.assertEqual(policy["max_holding_days"], 45)
        self.assertEqual(fair["verdict"], "EXCESSIVE_MARGIN")

    def test_business_error_reaches_the_client(self):
        async def check(s):
            out = await s.call_tool("match_direct_coop_buyers", {"product": "BANANAS", "quantity_kg": 10,
                                                                 "governorate": "Sfax"})
            return _field(out, "isError", "is_error"), out.content[0].text
        is_error, text = self.run_async(check)
        self.assertTrue(is_error)
        self.assertIn("Unknown product", text)


if __name__ == "__main__":
    unittest.main()
