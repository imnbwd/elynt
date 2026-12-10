"""Regressions for tool-call history, interrupted persistence, and side effects."""

from __future__ import annotations

import asyncio

import pytest

from elynt import Agent, AgentRuntime
from elynt.core.models import Message, ModelResponse, RunContext, ToolCall
from elynt.policies import AllowAllPolicy
from elynt.runtime.tool_history import inspect_tool_history
from elynt.sessions import InMemorySessionStore
from elynt.tools import ToolRegistry, tool
from elynt.tools.dispatcher import ToolDispatcher
from tests.conftest import ScriptedProvider


def test_call_id_may_be_reused_in_separate_completed_batches():
    messages = [
        Message(role="user", content="first"),
        Message(role="assistant", tool_calls=[ToolCall(id="shared", name="one")]),
        Message(role="tool", tool_call_id="shared", content="ok", name="one"),
        Message(role="assistant", tool_calls=[ToolCall(id="shared", name="two")]),
        Message(role="tool", tool_call_id="shared", content="ok", name="two"),
    ]
    state = inspect_tool_history(messages)
    assert state.is_valid
    assert state.outstanding == ()


@pytest.mark.asyncio
async def test_reused_tool_call_id_does_not_break_followup_session():
    @tool
    async def echo(value: str) -> str:
        return value

    provider = ScriptedProvider([
        ModelResponse(message=Message(
            role="assistant",
            tool_calls=[ToolCall(id="shared", name="echo", arguments={"value": "a"})],
        )),
        ModelResponse(message=Message(
            role="assistant",
            tool_calls=[ToolCall(id="shared", name="echo", arguments={"value": "b"})],
        )),
        ModelResponse(message=Message(role="assistant", content="done")),
        ModelResponse(message=Message(role="assistant", content="still valid")),
    ])
    runtime = AgentRuntime(provider)
    agent = Agent("agent", "Help.", tools=[echo])
    first = await runtime.run(agent, "go")
    second = await runtime.run(agent, "continue", session_id=first.session_id)
    assert first.output == "done"
    assert second.output == "still valid"


class InterruptedAssistantStore(InMemorySessionStore):
    def __init__(self, *, commit_before_cancel: bool) -> None:
        super().__init__()
        self.commit_before_cancel = commit_before_cancel
        self.interrupt_next_batch = False

    async def append_message(self, session_id: str, message: Message) -> None:
        if self.interrupt_next_batch and message.role == "assistant" and message.tool_calls:
            self.interrupt_next_batch = False
            if self.commit_before_cancel:
                await super().append_message(session_id, message)
            raise asyncio.CancelledError()
        await super().append_message(session_id, message)


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_before_cancel", [True, False])
async def test_interrupted_batch_append_never_leaves_orphaned_tool_results(
    commit_before_cancel: bool,
):
    store = InterruptedAssistantStore(commit_before_cancel=commit_before_cancel)
    session = await store.create_session("agent")
    # An earlier settled batch deliberately uses the same provider call ID.
    await store.append_message(session.id, Message(role="user", content="previous"))
    await store.append_message(session.id, Message(
        role="assistant", tool_calls=[ToolCall(id="shared", name="write")],
    ))
    await store.append_message(session.id, Message(
        role="tool", tool_call_id="shared", name="write", content="ok",
    ))

    @tool
    async def write() -> str:
        raise AssertionError("The cancelled batch must never execute.")

    provider = ScriptedProvider([
        ModelResponse(message=Message(
            role="assistant", tool_calls=[ToolCall(id="shared", name="write")],
        )),
        ModelResponse(message=Message(role="assistant", content="continued")),
    ])
    runtime = AgentRuntime(provider, session_store=store)
    agent = Agent("agent", "Help.", tools=[write])
    store.interrupt_next_batch = True

    with pytest.raises(asyncio.CancelledError):
        await runtime.run(agent, "start", session_id=session.id)

    history = await store.list_messages(session.id)
    if commit_before_cancel:
        assert [m.role for m in history] == [
            "user", "assistant", "tool", "user", "assistant", "tool",
        ]
        assert "not started" in (history[-1].content or "")
    else:
        assert [m.role for m in history] == ["user", "assistant", "tool", "user"]

    assert inspect_tool_history(history).is_valid
    assert not inspect_tool_history(history).outstanding
    assert runtime._active_sessions == set()
    assert next(iter(store._runs.values()))["status"] == "cancelled"
    followup = await runtime.run(agent, "continue", session_id=session.id)
    assert followup.output == "continued"


@pytest.mark.asyncio
async def test_exception_after_tool_side_effect_is_unknown_and_not_retryable():
    writes: list[str] = []

    @tool
    async def external_write() -> str:
        writes.append("written")
        raise RuntimeError("a private remote failure")

    dispatcher = ToolDispatcher(ToolRegistry([external_write]), AllowAllPolicy())
    result = await dispatcher.execute(
        ToolCall(name="external_write"),
        RunContext(run_id="run", session_id="session", agent_name="agent"),
    )

    assert writes == ["written"]
    assert result.is_error
    assert result.metadata["error_type"] == "RuntimeError"
    assert result.metadata["execution_state"] == "unknown"
    assert result.metadata["retryable"] is False
    assert "Do not retry automatically" in result.content
    assert "private remote failure" not in result.content


@pytest.mark.asyncio
async def test_exception_before_dispatch_is_not_started():
    @tool
    async def harmless() -> str:
        return "ok"

    class BrokenPolicy:
        async def authorize(self, call, context):
            raise RuntimeError("authorization backend unavailable")

    dispatcher = ToolDispatcher(ToolRegistry([harmless]), BrokenPolicy())
    result = await dispatcher.execute(
        ToolCall(name="harmless"),
        RunContext(run_id="run", session_id="session", agent_name="agent"),
    )
    assert result.is_error
    assert result.metadata["execution_state"] == "not_started"
    assert "authorization backend unavailable" not in result.content
