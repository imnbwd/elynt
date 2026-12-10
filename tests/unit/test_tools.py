from __future__ import annotations

import asyncio
import time
from enum import StrEnum

import pytest
from pydantic import BaseModel

from elynt.core.models import RunContext, ToolCall
from elynt.policies import AllowAllPolicy, PolicyDecision
from elynt.tools import ToolRegistry, tool
from elynt.tools.dispatcher import ToolDispatcher


@tool
def add(left: int, right: int) -> int:
    """Add two integers."""
    return left + right


@pytest.mark.asyncio
async def test_tool_generates_schema_and_executes():
    registry = ToolRegistry([add])
    assert registry.definitions[0].name == "add"
    assert "left" in registry.definitions[0].parameters["properties"]

    dispatcher = ToolDispatcher(registry, AllowAllPolicy())
    result = await dispatcher.execute(
        ToolCall(name="add", arguments={"left": 2, "right": 3}),
        RunContext(run_id="r1", session_id="s1", agent_name="test"),
    )
    assert result.content == "5"
    assert result.is_error is False


@pytest.mark.asyncio
async def test_tool_validation_errors_are_structured():
    dispatcher = ToolDispatcher(ToolRegistry([add]), AllowAllPolicy())
    result = await dispatcher.execute(
        ToolCall(name="add", arguments={"left": "bad", "right": 3}),
        RunContext(run_id="r1", session_id="s1", agent_name="test"),
    )
    assert result.is_error is True
    assert "Invalid arguments" in result.content
    assert "bad" not in result.content


class DenyPolicy:
    async def authorize(self, tool_call, context):
        return PolicyDecision.DENY


@pytest.mark.asyncio
async def test_policy_can_deny_tool_execution():
    dispatcher = ToolDispatcher(ToolRegistry([add]), DenyPolicy())
    result = await dispatcher.execute(
        ToolCall(name="add", arguments={"left": 2, "right": 3}),
        RunContext(run_id="r1", session_id="s1", agent_name="test"),
    )
    assert result.is_error is True
    assert result.metadata["policy_decision"] == "deny"


@pytest.mark.asyncio
async def test_sync_tool_does_not_block_event_loop():
    @tool
    def slow_tool(value: int) -> int:
        time.sleep(0.05)
        return value + 1

    task = asyncio.create_task(
        ToolDispatcher(ToolRegistry([slow_tool]), AllowAllPolicy()).execute(
            ToolCall(name="slow_tool", arguments={"value": 4}),
            RunContext(run_id="r1", session_id="s1", agent_name="test"),
        )
    )
    await asyncio.sleep(0.005)
    assert not task.done()
    result = await task
    assert result.content == "5"


class Mode(StrEnum):
    SAFE = "safe"


class Payload(BaseModel):
    name: str
    count: int


@pytest.mark.asyncio
async def test_tool_preserves_validated_model_and_enum_parameters():
    @tool
    def inspect_payload(payload: Payload, mode: Mode) -> str:
        return f"{payload.name}:{payload.count}:{mode.value}"

    dispatcher = ToolDispatcher(ToolRegistry([inspect_payload]), AllowAllPolicy())
    result = await dispatcher.execute(
        ToolCall(
            name="inspect_payload",
            arguments={"payload": {"name": "item", "count": 2}, "mode": "safe"},
        ),
        RunContext(run_id="r1", session_id="s1", agent_name="test"),
    )
    assert result.content == "item:2:safe"
    assert result.is_error is False
