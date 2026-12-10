from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.exceptions import (
    ContextBudgetError,
    ProviderError,
    RetryableProviderError,
)
from elynt.core.models import (
    Message,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    RunContext,
    ToolCall,
    ToolDefinition,
)
from elynt.models.base import BaseModelProvider
from elynt.policies import AllowAllPolicy
from elynt.runtime.context import ContextBuilder, HeuristicTokenEstimator
from elynt.sessions import InMemorySessionStore
from elynt.tools import ToolRegistry, tool
from elynt.tools.dispatcher import ToolDispatcher


class LengthEstimator:
    """Deterministic fake estimator for reasoning about budget boundaries."""

    def estimate(self, messages: list[Message], tools: list[ToolDefinition]) -> int:
        return sum(len(message.model_dump_json()) for message in messages) + sum(
            len(tool.model_dump_json()) for tool in tools
        )


def test_context_budget_drops_complete_old_turns_but_preserves_tool_chain():
    old_call = ToolCall(id="old-id", name="lookup")
    new_call = ToolCall(id="new-id", name="lookup")
    messages = [
        Message(role="system", content="System"),
        Message(role="user", content="First question"),
        Message(role="assistant", tool_calls=[old_call]),
        Message(role="tool", tool_call_id=old_call.id, name="lookup", content="old result"),
        Message(role="user", content="Second question"),
        Message(role="assistant", tool_calls=[new_call]),
        Message(role="tool", tool_call_id=new_call.id, name="lookup", content="new result"),
    ]
    builder = ContextBuilder(estimator=LengthEstimator())
    desired = [messages[0], *messages[4:]]
    budget = builder.estimator.estimate(desired, [])
    chosen, removed, estimated = builder.fit_to_budget(
        messages, [], input_token_budget=budget
    )
    assert chosen == desired
    assert removed == 3
    assert estimated <= budget
    assert chosen[-1].tool_call_id == chosen[-2].tool_calls[0].id


def test_context_budget_rejects_oversized_latest_turn_without_truncating():
    builder = ContextBuilder(estimator=LengthEstimator())
    messages = [
        Message(role="system", content="Be helpful"),
        Message(role="user", content="x" * 200),
    ]
    with pytest.raises(ContextBudgetError, match="latest|fixed|instructions"):
        builder.fit_to_budget(messages, [], input_token_budget=100)
    assert messages[-1].content == "x" * 200


def test_context_budget_counts_tool_definitions_and_unicode():
    messages = [
        Message(role="system", content="hello"),
        Message(role="user", content="你好世界"),
    ]
    tool = ToolDefinition(
        name="search", description="Very large tool description " * 30, parameters={}
    )
    builder = ContextBuilder()
    estimate = builder.estimator.estimate(messages, [tool])
    assert estimate > builder.estimator.estimate(messages, [])
    assert HeuristicTokenEstimator._count("你好世界") == 4
    with pytest.raises(ContextBudgetError):
        builder.fit_to_budget(messages, [tool], input_token_budget=estimate - 1)


def test_invalid_runtime_budget_and_retry_config():
    with pytest.raises(ValueError, match="reserved output"):
        RuntimeConfig(max_context_tokens=100, reserved_output_tokens=100)
    with pytest.raises(ValueError, match="max_tool_output_chars"):
        RuntimeConfig(max_tool_output_chars=63)
    with pytest.raises(ValueError, match="max_model_attempts"):
        RuntimeConfig(max_model_attempts=0)
    with pytest.raises(ValueError, match="retry"):
        RuntimeConfig(retry_initial_delay=2.0, retry_max_delay=1.0)


@tool
def large_tool() -> str:
    """Return a large payload."""
    return "x" * 400


@tool
def broken_tool() -> None:
    """Raise a verbose error."""
    raise ValueError("bad" * 200)


@pytest.mark.asyncio
async def test_tool_output_limit_applies_to_success_and_errors():
    dispatcher = ToolDispatcher(
        ToolRegistry([large_tool, broken_tool]),
        AllowAllPolicy(),
        max_output_chars=80,
    )
    context = RunContext(run_id="r", session_id="s", agent_name="a")
    success = await dispatcher.execute(ToolCall(name="large_tool"), context)
    failure = await dispatcher.execute(ToolCall(name="broken_tool"), context)
    for result in (success, failure):
        assert len(result.content) == 80
        assert result.content.endswith("[tool output truncated]")
        assert result.metadata["truncated"] is True
        assert result.metadata["original_length"] > 80
    assert success.is_error is False
    assert failure.is_error is True


class ResponsesProvider(BaseModelProvider):
    def __init__(self, responses: list[ModelResponse]) -> None:
        self.responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return self.responses.pop(0)


@pytest.mark.asyncio
async def test_runtime_limits_tool_output_in_next_provider_request():
    provider = ResponsesProvider(
        [
            ModelResponse(
                message=Message(role="assistant", tool_calls=[ToolCall(name="large_tool")])
            ),
            ModelResponse(message=Message(role="assistant", content="Done")),
        ]
    )
    runtime = AgentRuntime(
        model=provider,
        config=RuntimeConfig(max_tool_output_chars=80),
    )
    await runtime.run(Agent("agent", "Use tool", tools=[large_tool]), "Go")
    result = provider.requests[1].messages[-1]
    assert result.role == "tool"
    assert len(result.content or "") == 80


@pytest.mark.asyncio
async def test_runtime_trims_old_turns_only_in_model_request():
    provider = ResponsesProvider(
        [
            ModelResponse(message=Message(role="assistant", content="A" * 400)),
            ModelResponse(message=Message(role="assistant", content="Done")),
        ]
    )
    store = InMemorySessionStore()
    runtime = AgentRuntime(
        model=provider,
        session_store=store,
        config=RuntimeConfig(
            max_context_tokens=500,
            max_tokens=30,
            max_history_messages=50,
        ),
        token_estimator=LengthEstimator(),
    )
    agent = Agent("a", "Answer")
    first = await runtime.run(agent, "First")
    events = [
        item
        async for item in runtime.run_stream(agent, "Second", session_id=first.session_id)
    ]
    assert any(event.type == "context.trimmed" for event in events)
    assert [m.content for m in provider.requests[1].messages if m.role == "user"] == [
        "Second"
    ]
    assert len(await store.list_messages(first.session_id)) == 4


class FlakyProvider(BaseModelProvider):
    def __init__(self, failures: int, error: type[Exception] = RetryableProviderError) -> None:
        self.failures = failures
        self.error = error
        self.attempts = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.attempts += 1
        if self.attempts <= self.failures:
            raise self.error("transient model failure")
        return ModelResponse(message=Message(role="assistant", content="Recovered"))


@pytest.mark.asyncio
async def test_retryable_provider_error_retries_then_succeeds():
    provider = FlakyProvider(failures=2)
    runtime = AgentRuntime(
        model=provider,
        config=RuntimeConfig(max_model_attempts=3, retry_initial_delay=0),
    )
    events = [
        event
        async for event in runtime.run_stream(Agent("a", "Help"), "Hi")
    ]
    assert provider.attempts == 3
    assert [e.type for e in events].count("model.retrying") == 2
    assert events[-1].result.output == "Recovered"


@pytest.mark.asyncio
async def test_permanent_provider_error_does_not_retry():
    provider = FlakyProvider(failures=10, error=ProviderError)
    runtime = AgentRuntime(
        model=provider,
        config=RuntimeConfig(max_model_attempts=3, retry_initial_delay=0),
    )
    with pytest.raises(ProviderError):
        await runtime.run(Agent("a", "Help"), "Hi")
    assert provider.attempts == 1


@pytest.mark.asyncio
async def test_retry_exhaustion_marks_run_failed():
    provider = FlakyProvider(failures=10)
    store = InMemorySessionStore()
    runtime = AgentRuntime(
        model=provider,
        session_store=store,
        config=RuntimeConfig(max_model_attempts=3, retry_initial_delay=0),
    )
    with pytest.raises(RetryableProviderError):
        await runtime.run(Agent("a", "Help"), "Hi")
    assert provider.attempts == 3
    assert next(iter(store._runs.values()))["status"] == "failed"


class PartialStreamProvider(BaseModelProvider):
    def __init__(self) -> None:
        self.attempts = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        raise AssertionError("stream should be called")

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.attempts += 1
        yield ModelStreamEvent(kind="text_delta", delta="already sent")
        raise RetryableProviderError("connection dropped")


@pytest.mark.asyncio
async def test_stream_is_not_replayed_after_partial_output():
    provider = PartialStreamProvider()
    runtime = AgentRuntime(
        model=provider, config=RuntimeConfig(max_model_attempts=3, retry_initial_delay=0)
    )
    seen: list[str] = []
    with pytest.raises(RetryableProviderError):
        async for event in runtime.run_stream(Agent("a", "Help"), "Hi"):
            seen.append(event.type)
    assert provider.attempts == 1
    assert seen.count("text_delta") == 1
    assert "model.retrying" not in seen
    assert seen[-1] == "run.failed"
