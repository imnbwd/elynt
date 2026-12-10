"""Optional integration smoke test against the official MCP Python SDK v2."""

from __future__ import annotations

import pytest

pytest.importorskip("mcp")
from mcp import Client
from mcp.server import MCPServer

from elynt.core.models import RunContext, ToolCall
from elynt.mcp import load_mcp_tools
from elynt.policies import AllowAllPolicy
from elynt.tools import ToolRegistry
from elynt.tools.dispatcher import ToolDispatcher


@pytest.mark.asyncio
async def test_official_mcp_client_round_trips_through_elynt_tool_protocol():
    server = MCPServer("elynt-adapter-test")

    @server.tool()
    def greet(name: str) -> str:
        """Return a friendly greeting."""
        return f"Hello, {name}!"

    async with Client(server) as client:
        tools = await load_mcp_tools(client, namespace="sdk")
        assert len(tools) == 1
        assert tools[0].definition.name == "sdk__greet"
        assert "name" in tools[0].definition.parameters["properties"]

        dispatcher = ToolDispatcher(ToolRegistry(tools), AllowAllPolicy())
        result = await dispatcher.execute(
            ToolCall(name="sdk__greet", arguments={"name": "Ada"}),
            RunContext(run_id="r", session_id="s", agent_name="agent"),
        )

    assert not result.is_error
    assert "Hello, Ada!" in result.content
    assert result.metadata["source"] == "mcp"
