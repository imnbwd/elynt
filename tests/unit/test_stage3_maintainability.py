"""Regression tests for finite RuntimeConfig values and session preparation."""

from __future__ import annotations

from math import inf, nan

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.exceptions import SessionRecoveryRequiredError, SessionScopeError
from elynt.core.models import Message, ModelResponse, ToolCall
from elynt.sessions import InMemorySessionStore
from tests.conftest import ScriptedProvider


@pytest.mark.parametrize(("field", "value"), [
    ("timeout", nan),
    ("timeout", inf),
    ("tool_timeout", -inf),
    ("retry_initial_delay", nan),
    ("retry_initial_delay", inf),
    ("retry_max_delay", nan),
    ("retry_max_delay", inf),
    ("summary_trigger_ratio", nan),
    ("summary_trigger_ratio", inf),
    ("temperature", nan),
    ("temperature", -inf),
])
def test_nonfinite_runtime_options_are_rejected(field, value):
    with pytest.raises(ValueError):
        RuntimeConfig(**{field: value})


def test_finite_runtime_options_remain_compatible():
    config = RuntimeConfig(
        timeout=1.5,
        tool_timeout=0.1,
        retry_initial_delay=0,
        retry_max_delay=0,
        summary_trigger_ratio=1,
        temperature=0,
    )
    assert config.retry_initial_delay == 0
    assert config.summary_trigger_ratio == 1


@pytest.mark.asyncio
async def test_failed_history_validation_releases_session_guard():
    store = InMemorySessionStore()
    session = await store.create_session("agent")
    await store.append_message(
        session.id,
        Message(role="assistant", tool_calls=[ToolCall(id="pending", name="write")]),
    )
    runtime = AgentRuntime(ScriptedProvider([]), session_store=store)
    with pytest.raises(SessionRecoveryRequiredError):
        await runtime.run(Agent("agent", "Help"), "start", session_id=session.id)
    assert not runtime._active_sessions
    # The run claim is persisted before history validation, so a rejected
    # preparation leaves one terminal failed record rather than no record.
    assert len(store._runs) == 1
    record = next(iter(store._runs.values()))
    assert record["status"] == "failed"
    assert record["error"] == "SessionRecoveryRequiredError"


@pytest.mark.asyncio
async def test_scope_mismatch_does_not_create_run_or_change_history():
    store = InMemorySessionStore()
    session = await store.create_session("agent", owner_scope="alice")
    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", content="unused"))
    ])
    runtime = AgentRuntime(provider, session_store=store)
    with pytest.raises(SessionScopeError):
        await runtime.run(
            Agent("agent", "Help"),
            "start",
            session_id=session.id,
            owner_scope="bob",
        )
    assert not runtime._active_sessions
    assert not store._runs
    assert await store.list_messages(session.id) == []
    assert not provider.requests


@pytest.mark.asyncio
async def test_session_reuse_with_a_different_agent_is_a_scope_error():
    store = InMemorySessionStore()
    session = await store.create_session("first-agent")
    provider = ScriptedProvider([])
    runtime = AgentRuntime(provider, session_store=store)
    with pytest.raises(SessionScopeError):
        await runtime.run(
            Agent("second-agent", "Help"),
            "start",
            session_id=session.id,
        )
    assert not runtime._active_sessions
    assert not store._runs
    assert not provider.requests
