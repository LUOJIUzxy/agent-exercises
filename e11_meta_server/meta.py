"""One meta-server: an MCP server in front of others that exposes four meta-tools.

The tool names are the ones Uber describes for its MCP gateway ("Omni MCP"):
discover_server, discover_tools, get_tool_schema, invoke_tool. The agent loads four small
schemas instead of every tool's schema and pays for a schema only when it needs that tool.

    uv run python -m e11_meta_server.meta      # token comparison, then a real-model run each way
"""

from __future__ import annotations

import json
import re
from typing import Any

from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from e11_meta_server.servers import DESCRIPTIONS, all_servers
from harness import Tool, count_tokens
from mcp_bridge import Bridge, result_text


def build_omni(downstream: dict[str, MCPServer], descriptions: dict[str, str]) -> MCPServer:
    omni = MCPServer("omni")

    async def listing(server: str) -> list[Any]:
        async with Client(downstream[server]) as client:
            return (await client.list_tools()).tools

    def known(server: str) -> None:
        if server not in downstream:
            raise ToolError(f"unknown server '{server}'; servers are: {', '.join(downstream)}")

    @omni.tool()
    async def discover_server(query: str) -> list[dict[str, str]]:
        """Find servers for what you want to do. query is a few words of intent. Returns servers with a description, best match first."""
        wanted = set(re.findall(r"[a-z]+", query.lower()))
        scored = []
        for name, description in descriptions.items():
            tool_words = " ".join(f"{t.name} {t.description}" for t in await listing(name))
            words = set(re.findall(r"[a-z]+", f"{name} {description} {tool_words}".lower()))
            scored.append((len(wanted & words), name, description))
        best = [s for s in sorted(scored, reverse=True) if s[0] > 0] or sorted(scored, reverse=True)
        return [{"server": name, "description": description} for _, name, description in best]

    @omni.tool()
    async def discover_tools(server: str) -> list[dict[str, str]]:
        """List the tools of one server: name and a one-line summary, without argument schemas."""
        known(server)
        return [{"tool": t.name, "summary": (t.description or "").split(". ")[0]} for t in await listing(server)]

    @omni.tool()
    async def get_tool_schema(server: str, tool: str) -> dict[str, Any]:
        """Get the full description and JSON argument schema of one tool. Call this before invoke_tool."""
        known(server)
        found = next((t for t in await listing(server) if t.name == tool), None)
        if found is None:
            raise ToolError(f"server '{server}' has no tool '{tool}'")
        return {"tool": found.name, "description": found.description, "arguments": found.input_schema}

    @omni.tool()
    async def invoke_tool(server: str, tool: str, arguments: dict[str, Any]) -> str:
        """Call a tool on a server with arguments that match its schema. Returns the tool's result as text."""
        known(server)
        async with Client(downstream[server]) as client:
            return result_text(await client.call_tool(tool, arguments))

    return omni


def schema_tokens(tools: list[Tool]) -> int:
    return count_tokens(json.dumps([t.spec() for t in tools]))


def direct_tools(bridges: dict[str, Bridge]) -> list[Tool]:
    """Every tool of every server loaded up front, the usual way."""
    return [t for name, bridge in bridges.items() for t in bridge.tools(prefix=f"{name}__")]


TASK = "How many units of SKU-204 are in stock, and how many kilometres is it by road from Leipzig to Munich?"


def main() -> None:
    from harness import OpenAIModel, run

    servers = all_servers()
    bridges = {name: Bridge(server) for name, server in servers.items()}
    omni = Bridge(build_omni(servers, DESCRIPTIONS))
    direct, meta = direct_tools(bridges), omni.tools()
    print(f"schemas loaded up front: direct {len(direct)} tools = {schema_tokens(direct)} tokens, "
          f"meta {len(meta)} tools = {schema_tokens(meta)} tokens")
    per_tool = schema_tokens(direct) / len(direct)
    print(f"average tool schema: {per_tool:.0f} tokens; at Uber's 5000 tools that is about {per_tool * 5000:,.0f} tokens per request")
    for name, tools in [("direct", direct), ("meta", meta)]:
        model = OpenAIModel()
        messages = [{"role": "user", "content": TASK}]
        answer = run(model, messages, tools, max_steps=16)
        called = [c["function"]["name"] for m in messages for c in m.get("tool_calls", [])]
        print(f"{name:<6} model calls={len(model.usage)} prompt tokens={sum(u['prompt'] for u in model.usage)} "
              f"tool calls={len(called)}: {called}")
        print(f"       answer: {answer.replace(chr(10), ' ')[:140]}")


if __name__ == "__main__":
    main()
