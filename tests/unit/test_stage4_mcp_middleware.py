from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from elynt import Agent, AgentRuntime
from elynt.core.models import Message, ModelResponse, RunContext, ToolCall
from elynt.mcp import load_mcp_tools
from elynt.policies import AllowAllPolicy, PolicyDecision
from elynt.tools import ToolOutput, ToolRegistry, tool
from elynt.tools.dispatcher import ToolDispatcher
from tests.conftest import ScriptedProvider


def context() -> RunContext:
    return RunContext(run_id="r1", session_id="s1", agent_name="a")


@pytest.mark.asyncio
async def test_middleware_order_and_argument_override_preserve_tool_identity():
    events: list[str] = []

    @tool
    async def double(value: int) -> int:
        events.append("tool")
        return value * 2

    async def first(call, execution, call_next):
        events.append("first:before")
        assert execution.tool_call_id == call.id
        result = await call_next({"value": call.arguments["value"] + 1})
        events.append("first:after")
        return result

    async def second(call, execution, call_next):
        events.append("second:before")
        result = await call_next(call.arguments)
        events.append("second:after")
        return result

    call = ToolCall(id="c1", name="double", arguments={"value": 3})
    dispatcher = ToolDispatcher(
        ToolRegistry([double]), AllowAllPolicy(), middlewares=[first, second]
    )
    result = await dispatcher.execute(call, context())

    assert result.content == "8"
    assert call.arguments == {"value": 3}
    assert events == [
        "first:before", "second:before", "tool", "second:after", "first:after"
    ]


@pytest.mark.asyncio
async def test_middleware_can_return_structured_error_without_invoking_tool():
    invoked = False

    @tool
    async def write_data() -> str:
        nonlocal invoked
        invoked = True
        return "changed"

    async def interceptor(call, execution, call_next):
        return ToolOutput(
            content="The request needs approval",
            is_error=True,
            metadata={"kind": "approval_required"},
        )

    dispatcher = ToolDispatcher(
        ToolRegistry([write_data]), AllowAllPolicy(), middlewares=[interceptor]
    )
    result = await dispatcher.execute(ToolCall(name="write_data"), context())
    assert invoked is False
    assert result.is_error
    assert result.content == "The request needs approval"
    assert result.metadata == {"kind": "approval_required"}


@pytest.mark.asyncio
async def test_middleware_cannot_bypass_authorization():
    called = False

    @tool
    async def delete_all() -> str:
        return "never"

    async def middleware(call, execution, call_next):
        nonlocal called
        called = True
        return await call_next(call.arguments)

    class Deny:
        async def authorize(self, tool_call, run_context):
            return PolicyDecision.DENY

    result = await ToolDispatcher(
        ToolRegistry([delete_all]), Deny(), middlewares=[middleware]
    ).execute(ToolCall(name="delete_all"), context())

    assert result.is_error
    assert result.metadata["policy_decision"] == "deny"
    assert not called


@pytest.mark.asyncio
async def test_middleware_errors_are_sanitized_and_timeouts_stay_unknown():
    @tool
    async def read() -> str:
        return "ok"

    async def raise_secret(call, execution, call_next):
        raise RuntimeError("api_key=DO_NOT_LEAK")

    dispatcher = ToolDispatcher(
        ToolRegistry([read]), AllowAllPolicy(), middlewares=[raise_secret]
    )
    errored = await dispatcher.execute(ToolCall(name="read"), context())
    assert errored.is_error
    assert "DO_NOT_LEAK" not in errored.content

    async def slow(call, execution, call_next):
        await asyncio.Event().wait()

    timed = await ToolDispatcher(
        ToolRegistry([read]), AllowAllPolicy(), timeout=0.02, middlewares=[slow]
    ).execute(ToolCall(name="read"), context())
    assert timed.metadata["execution_state"] == "unknown"
    assert timed.metadata["retryable"] is False


@pytest.mark.asyncio
async def test_runtime_wires_middlewares_into_real_agent_loop():
    count: list[str] = []

    @tool
    async def fetch() -> str:
        return "data"

    async def middleware(call, execution, call_next):
        count.append(call.name)
        return await call_next(call.arguments)

    provider = ScriptedProvider([
        ModelResponse(message=Message(
            role="assistant", tool_calls=[ToolCall(id="c1", name="fetch")]
        )),
        ModelResponse(message=Message(role="assistant", content="Finished")),
    ])
    runtime = AgentRuntime(provider, tool_middlewares=[middleware])
    result = await runtime.run(Agent("a", "Help", tools=[fetch]), "start")

    assert result.output == "Finished"
    assert count == ["fetch"]
    with pytest.raises(AttributeError):
        runtime.tool_middlewares = ()


class FakeMCPClient:
    def __init__(self):
        schema = {"type": "object", "properties": {"value": {"type": "integer"}}}
        self.pages = {
            None: SimpleNamespace(
                tools=[SimpleNamespace(
                    name="add-one", description="Adds one", input_schema=schema
                )],
                next_cursor="page2",
            ),
            "page2": SimpleNamespace(
                tools=[SimpleNamespace(
                    name="plain.result", description="", input_schema={"type": "object"}
                )],
                next_cursor=None,
            ),
        }
        self.calls: list[tuple[str, dict]] = []
        self.responses = {
            "add-one": SimpleNamespace(
                is_error=False, structured_content={"value": 3}, content=[]
            ),
            "plain.result": SimpleNamespace(
                is_error=False, structured_content=None,
                content=[
                    SimpleNamespace(type="text", text="text result"),
                    SimpleNamespace(type="image", data="secret base64"),
                ],
            ),
        }

    async def list_tools(self, *, cursor=None):
        return self.pages[cursor]

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments))
        return self.responses[name]


@pytest.mark.asyncio
async def test_mcp_adapter_paginated_namespaced_tools_integrate_with_dispatcher():
    client = FakeMCPClient()
    remote_tools = await load_mcp_tools(client, namespace="work")

    assert [tool.definition.name for tool in remote_tools] == [
        "work__add-one", "work__plain_result"
    ]
    assert remote_tools[0].definition.parameters["properties"]["value"]["type"] == "integer"
    dispatcher = ToolDispatcher(ToolRegistry(remote_tools), AllowAllPolicy())
    first = await dispatcher.execute(
        ToolCall(name="work__add-one", arguments={"value": 2}), context()
    )
    second = await dispatcher.execute(ToolCall(name="work__plain_result"), context())

    assert first.content == '{"value": 3}' and not first.is_error
    assert second.content == "text result\n[MCP image content omitted]"
    assert "secret base64" not in second.content
    assert client.calls == [("add-one", {"value": 2}), ("plain.result", {})]


@pytest.mark.asyncio
async def test_mcp_tool_errors_are_not_marked_success_or_leak_remote_details():
    client = FakeMCPClient()
    client.responses["add-one"] = SimpleNamespace(
        is_error=True,
        structured_content=None,
        content=[SimpleNamespace(type="text", text="secret api key!")],
    )
    tools = await load_mcp_tools(client, namespace="mcp")
    dispatcher = ToolDispatcher(ToolRegistry(tools), AllowAllPolicy())
    error = await dispatcher.execute(ToolCall(name="mcp__add-one"), context())

    assert error.is_error
    assert error.metadata["source"] == "mcp"
    assert error.metadata["execution_state"] == "unknown"
    assert error.metadata["retryable"] is False
    assert "secret api key" not in error.content


@pytest.mark.asyncio
async def test_mcp_discovery_rejects_name_collisions_and_excessive_results():
    client = FakeMCPClient()
    with pytest.raises(ValueError, match="namespace"):
        await load_mcp_tools(client, namespace="../bad")
    with pytest.raises(ValueError, match="max_tools"):
        await load_mcp_tools(client, namespace="safe", max_tools=1)
    with pytest.raises(ValueError, match="max_pages"):
        await load_mcp_tools(client, namespace="safe", max_pages=1)

    schema = {"type": "object"}
    client.pages[None] = SimpleNamespace(
        tools=[
            SimpleNamespace(name="one.a", description="", input_schema=schema),
            SimpleNamespace(name="one_a", description="", input_schema=schema),
        ],
        next_cursor=None,
    )
    with pytest.raises(ValueError, match="Colliding"):
        await load_mcp_tools(client, namespace="safe")


@pytest.mark.asyncio
async def test_mcp_tool_output_is_bounded_by_normal_dispatcher():
    client = FakeMCPClient()
    client.responses["add-one"] = SimpleNamespace(
        is_error=False, structured_content={"text": "x" * 1000}, content=[]
    )
    tools = await load_mcp_tools(client, namespace="mcp")
    result = await ToolDispatcher(
        ToolRegistry(tools), AllowAllPolicy(), max_output_chars=100
    ).execute(ToolCall(name="mcp__add-one"), context())
    assert len(result.content) == 100
    assert result.metadata["truncated"] is True



@pytest.mark.asyncio
async def test_middleware_next_cannot_replay_side_effects():
    executed = 0

    @tool
    async def external_write() -> str:
        nonlocal executed
        executed += 1
        return "done"

    async def replaying_middleware(call, execution, call_next):
        await call_next(call.arguments)
        return await call_next(call.arguments)

    dispatcher = ToolDispatcher(
        ToolRegistry([external_write]), AllowAllPolicy(),
        middlewares=[replaying_middleware],
    )
    result = await dispatcher.execute(ToolCall(name="external_write"), context())

    assert executed == 1
    assert result.is_error
    assert "internal error" in result.content



@pytest.mark.asyncio
async def test_mcp_discovery_times_out_for_an_unresponsive_server():
    class HangingClient:
        async def list_tools(self, *, cursor=None):
            await asyncio.Event().wait()

    with pytest.raises(TimeoutError):
        await load_mcp_tools(HangingClient(), namespace="mcp", timeout=0.02)

    with pytest.raises(ValueError, match="timeout"):
        await load_mcp_tools(HangingClient(), namespace="mcp", timeout=0)


@pytest.mark.asyncio
async def test_mcp_namespaced_tools_must_fit_model_function_name_limit():
    client = FakeMCPClient()
    client.pages[None] = SimpleNamespace(
        tools=[
            SimpleNamespace(
                name="a" * 64,
                description="Too long after prefix",
                input_schema={"type": "object"},
            ),
        ],
        next_cursor=None,
    )
    with pytest.raises(ValueError, match="64-character"):
        await load_mcp_tools(client, namespace="work")

    # The full namespaced identifier is allowed up to 64 characters.
    client.pages[None].tools[0].name = "a" * (64 - len("work__"))
    tools = await load_mcp_tools(client, namespace="work")
    assert len(tools[0].definition.name) == 64
