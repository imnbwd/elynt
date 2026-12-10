"""Bridge MCP client tools into Elynt's ordinary Tool protocol.

This module has no hard dependency on the MCP SDK. Pass a connected official
mcp.Client (or any compatible client) and keep it open for the Agent run.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from copy import deepcopy
from typing import Any, Protocol

from elynt.core.models import ToolDefinition
from elynt.tools.base import ToolOutput

_VALID_NAMESPACE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*\Z")
_INVALID_NAME_CHAR = re.compile(r"[^A-Za-z0-9_-]")
_MAX_LOCAL_NAME_LENGTH = 64


class MCPClient(Protocol):
    """The subset of the official connected MCP Client used by this adapter."""

    async def list_tools(self, *, cursor: str | None = None) -> Any: ...

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> Any: ...


class MCPTool:
    """One namespaced remote tool; the caller owns the client's lifecycle."""

    def __init__(
        self,
        client: MCPClient,
        *,
        remote_name: str,
        local_name: str,
        description: str,
        input_schema: dict[str, Any],
    ) -> None:
        self.client = client
        self.remote_name = remote_name
        # ToolDefinition validates identifiers. No SDK-specific types leak out.
        self._definition = ToolDefinition(
            name=local_name,
            description=description,
            parameters=deepcopy(input_schema),
        )

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, arguments: dict[str, Any]) -> ToolOutput:
        response = await self.client.call_tool(self.remote_name, deepcopy(arguments))
        if getattr(response, "is_error", False):
            # A remote failure does not prove external side effects did not happen.
            # Do not leak untrusted remote diagnostics into the model.
            return ToolOutput(
                content=(
                    "MCP tool reported an error; outcome may be unknown. "
                    "Do not retry automatically; verify remote state."
                ),
                is_error=True,
                metadata={
                    "error_type": "mcp_tool_error",
                    "execution_state": "unknown",
                    "retryable": False,
                    "source": "mcp",
                },
            )

        structured = getattr(response, "structured_content", None)
        if structured is not None:
            content = json.dumps(structured, ensure_ascii=False, default=str)
        else:
            parts: list[str] = []
            for item in getattr(response, "content", []):
                if getattr(item, "type", None) == "text":
                    parts.append(item.text)
                else:
                    # Elynt's tool channel is text-only. Avoid accidentally
                    # stuffing base64 images/audio or embedded resources into
                    # the context, and don't silently claim to have rendered them.
                    kind = getattr(item, "type", "non-text")
                    parts.append(f"[MCP {kind} content omitted]")
            content = "\n".join(parts)
        return ToolOutput(content=content, metadata={"source": "mcp"})


async def load_mcp_tools(
    client: MCPClient,
    *,
    namespace: str,
    max_pages: int = 20,
    max_tools: int = 128,
    timeout: float = 30.0,
) -> tuple[MCPTool, ...]:
    """Discover a bounded, namespaced tool snapshot from an open MCP client.

    Names are normalized for common model function-name constraints. Conflicting
    normalized names are rejected rather than silently routed to another tool.
    Server-side tool discovery can change; explicitly reload to refresh.
    """
    if not _VALID_NAMESPACE.fullmatch(namespace):
        raise ValueError("namespace must be a nonempty model-safe identifier.")
    if max_pages < 1 or max_tools < 1:
        raise ValueError("max_pages and max_tools must be positive.")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive.")

    result: list[MCPTool] = []
    seen_names: set[str] = set()
    seen_cursors: set[str] = set()
    cursor: str | None = None
    # A single timeout bounds the *entire* discovery, including unresponsive
    # servers and multiple pages. Max page/tool counts are separate limits.
    async with asyncio.timeout(timeout):
        for _ in range(max_pages):
            page = await client.list_tools(cursor=cursor)
            for remote in page.tools:
                remote_name = remote.name
                if not remote_name or not remote_name.strip():
                    raise ValueError("MCP tool names cannot be blank.")
                normalized = _INVALID_NAME_CHAR.sub("_", remote_name)
                local_name = f"{namespace}__{normalized}"
                # Common model function-calling APIs reject names over 64
                # chars. Reject rather than silently truncate and risk a
                # collision or invoking a different remote tool.
                if len(local_name) > _MAX_LOCAL_NAME_LENGTH:
                    raise ValueError("MCP tool name exceeds the 64-character limit.")
                if local_name in seen_names:
                    raise ValueError(f"Colliding MCP tool name: '{local_name}'.")
                if len(result) >= max_tools:
                    raise ValueError("MCP tool listing exceeds max_tools.")
                seen_names.add(local_name)
                result.append(
                    MCPTool(
                        client,
                        remote_name=remote_name,
                        local_name=local_name,
                        description=remote.description or remote_name,
                        input_schema=remote.input_schema,
                    )
                )
            cursor = getattr(page, "next_cursor", None)
            if cursor is None:
                return tuple(result)
            if cursor in seen_cursors:
                raise ValueError("MCP server repeated a pagination cursor.")
            seen_cursors.add(cursor)
    raise ValueError("MCP tool listing exceeds max_pages.")
