from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from elynt import Agent, AgentRuntime
from elynt.core.models import (
    Message,
    ModelRequest,
    ModelResponse,
    RunContext,
    ToolCall,
)
from elynt.models.base import BaseModelProvider
from elynt.models.openai_compatible import OpenAICompatibleProvider
from elynt.policies import AllowAllPolicy
from elynt.tools import ToolExecutionContext, ToolRegistry, tool
from elynt.tools.dispatcher import ToolDispatcher
from tests.conftest import ScriptedProvider


@pytest.mark.asyncio
async def test_tool_timeout_is_reported_as_unknown_and_not_retryable():
    started = asyncio.Event()

    @tool
    async def wait_for_external_operation() -> str:
        started.set()
        await asyncio.Event().wait()
        return "finished"

    dispatcher = ToolDispatcher(
        ToolRegistry([wait_for_external_operation]),
        AllowAllPolicy(),
        timeout=0.05,
    )
    result = await dispatcher.execute(
        ToolCall(id="call-1", name="wait_for_external_operation"),
        RunContext(run_id="run-1", session_id="session-1", agent_name="agent"),
    )

    assert started.is_set()
    assert result.is_error is True
    assert result.metadata["error_type"] == "timeout"
    assert result.metadata["execution_state"] == "unknown"
    assert result.metadata["retryable"] is False
    assert "outcome unknown" in result.content
    assert "Do not retry" in result.content


@pytest.mark.asyncio
async def test_timed_out_sync_tool_may_continue_in_worker_thread():
    started = threading.Event()
    release = threading.Event()

    @tool
    def slow_side_effect() -> str:
        started.set()
        release.wait(timeout=2)
        return "finished"

    dispatcher = ToolDispatcher(
        ToolRegistry([slow_side_effect]),
        AllowAllPolicy(),
        timeout=0.1,
    )
    execution = asyncio.create_task(
        dispatcher.execute(
            ToolCall(id="call-1", name="slow_side_effect"),
            RunContext(run_id="run-1", session_id="session-1", agent_name="agent"),
        )
    )
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 1), timeout=1)
        result = await execution
        assert started.is_set()
        assert result.metadata["execution_state"] == "unknown"
        assert result.metadata["retryable"] is False
    finally:
        release.set()


@pytest.mark.asyncio
async def test_tool_execution_context_is_injected_and_not_exposed_in_schema():
    received: list[ToolExecutionContext] = []

    @tool
    def create_record(
        title: str,
        *,
        tool_context: ToolExecutionContext,
    ) -> str:
        received.append(tool_context)
        return tool_context.idempotency_key

    registered = ToolRegistry([create_record])
    properties = registered.definitions[0].parameters["properties"]
    assert set(properties) == {"title"}

    call = ToolCall(
        id="call-1",
        name="create_record",
        arguments={"title": "Example"},
    )
    context = RunContext(run_id="run-1", session_id="session-1", agent_name="agent")
    dispatcher = ToolDispatcher(registered, AllowAllPolicy())

    first = await dispatcher.execute(call, context)
    second = await dispatcher.execute(call, context)

    assert first.content == second.content
    assert len(received) == 2
    assert received[0].run_id == "run-1"
    assert received[0].session_id == "session-1"
    assert received[0].tool_call_id == "call-1"
    assert len(received[0].idempotency_key) == 64


@pytest.mark.asyncio
async def test_model_turns_with_reused_call_ids_get_distinct_idempotency_keys():
    keys: list[str] = []
    inputs: list[str] = []

    @tool
    async def record(
        value: str,
        *,
        tool_context: ToolExecutionContext,
    ) -> str:
        keys.append(tool_context.idempotency_key)
        inputs.append(value)
        return value

    provider = ScriptedProvider(
        [
            ModelResponse(message=Message(
                role="assistant",
                tool_calls=[ToolCall(id="call_0", name="record", arguments={"value": "first"})],
            )),
            ModelResponse(message=Message(
                role="assistant",
                tool_calls=[ToolCall(id="call_0", name="record", arguments={"value": "second"})],
            )),
            ModelResponse(message=Message(role="assistant", content="Done")),
        ]
    )
    runtime = AgentRuntime(provider)
    result = await runtime.run(Agent("agent", "Run both", tools=[record]), "Go")

    assert result.output == "Done"
    assert inputs == ["first", "second"]
    assert len(keys) == 2
    assert keys[0] != keys[1]


@pytest.mark.asyncio
async def test_dispatcher_invocation_id_is_stable_for_retries():
    @tool
    async def write(
        *,
        tool_context: ToolExecutionContext,
    ) -> str:
        return tool_context.idempotency_key

    dispatcher = ToolDispatcher(ToolRegistry([write]), AllowAllPolicy())
    call = ToolCall(id="call_0", name="write")
    context = RunContext(run_id="run", session_id="session", agent_name="agent")
    first = await dispatcher.execute(call, context, invocation_id="1:0")
    repeated = await dispatcher.execute(call, context, invocation_id="1:0")
    second = await dispatcher.execute(call, context, invocation_id="2:0")

    assert first.content == repeated.content
    assert second.content != first.content


@pytest.mark.asyncio
async def test_tool_exception_details_are_not_exposed_to_model_or_default_logs(caplog):
    secret = "private-token-should-not-leak"

    @tool
    def broken_tool() -> None:
        raise RuntimeError(secret)

    result = await ToolDispatcher(
        ToolRegistry([broken_tool]),
        AllowAllPolicy(),
    ).execute(
        ToolCall(name="broken_tool"),
        RunContext(run_id="run-1", session_id="session-1", agent_name="agent"),
    )

    assert result.is_error is True
    assert secret not in result.content
    assert "internal error" in result.content
    assert result.metadata["error_type"] == "RuntimeError"
    assert secret not in caplog.text


class FakeStream:
    def __init__(self, *, block: bool = False, fail: bool = False) -> None:
        self.block = block
        self.fail = fail
        self.started = asyncio.Event()
        self.closed = asyncio.Event()
        self._yielded = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        if self.fail:
            raise RuntimeError("provider stream failed")
        if self._yielded:
            raise StopAsyncIteration
        self._yielded = True
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="hello", tool_calls=[]),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    async def aclose(self):
        self.closed.set()


class FakeCompletions:
    def __init__(self, stream: FakeStream) -> None:
        self.stream = stream

    async def create(self, **kwargs):
        return self.stream


def make_provider(stream: FakeStream) -> OpenAICompatibleProvider:
    provider = object.__new__(OpenAICompatibleProvider)
    provider.model = "test-model"
    provider.include_stream_usage = False
    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions(stream))
    )
    provider._closed = False
    return provider


@pytest.mark.asyncio
async def test_provider_closes_stream_after_normal_completion():
    stream = FakeStream()
    provider = make_provider(stream)

    events = [
        event
        async for event in provider.stream(
            ModelRequest(messages=[Message(role="user", content="Hi")])
        )
    ]

    assert events[-1].kind == "response"
    assert stream.closed.is_set()


@pytest.mark.asyncio
async def test_provider_closes_stream_after_provider_error():
    from elynt.core.exceptions import ProviderError

    stream = FakeStream(fail=True)
    provider = make_provider(stream)

    with pytest.raises(ProviderError):
        async for _ in provider.stream(
            ModelRequest(messages=[Message(role="user", content="Hi")])
        ):
            pass

    assert stream.closed.is_set()


@pytest.mark.asyncio
async def test_provider_closes_stream_when_consumer_is_cancelled():
    stream = FakeStream(block=True)
    provider = make_provider(stream)

    async def consume():
        async for _ in provider.stream(
            ModelRequest(messages=[Message(role="user", content="Hi")])
        ):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(stream.started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert stream.closed.is_set()


@pytest.mark.asyncio
async def test_openai_provider_closes_client_once():
    class FakeClient:
        def __init__(self) -> None:
            self.close_calls = 0

        async def close(self) -> None:
            self.close_calls += 1

    provider = object.__new__(OpenAICompatibleProvider)
    provider._client = FakeClient()
    provider._closed = False

    await provider.aclose()
    await provider.aclose()

    assert provider._client.close_calls == 1


@pytest.mark.asyncio
async def test_base_provider_supports_async_context_manager():
    class ClosableProvider(BaseModelProvider):
        def __init__(self) -> None:
            self.closed = False

        async def complete(self, request):
            raise AssertionError("not used")

        async def aclose(self) -> None:
            self.closed = True

    provider = ClosableProvider()
    async with provider as entered:
        assert entered is provider
        assert provider.closed is False

    assert provider.closed is True
