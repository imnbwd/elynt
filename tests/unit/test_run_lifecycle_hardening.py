from __future__ import annotations

import asyncio

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.exceptions import (
    ProviderError,
    SessionRecoveryRequiredError,
    SessionScopeError,
)
from elynt.core.models import Message, ModelResponse, ToolCall
from elynt.models.base import BaseModelProvider
from elynt.sessions import InMemorySessionStore, SQLiteSessionStore
from elynt.tools import tool
from tests.conftest import ScriptedProvider


@pytest.mark.asyncio
async def test_cancellation_settles_all_calls_in_multi_tool_batch():
    started = asyncio.Event()
    never_executed = False

    @tool
    async def long_task() -> str:
        """A slow, potentially side-effecting task."""
        started.set()
        await asyncio.Event().wait()
        return "finished"

    @tool
    def other_task() -> str:
        """Must not run after cancellation."""
        nonlocal never_executed
        never_executed = True
        return "unexpected"

    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", tool_calls=[
            ToolCall(id="c1", name="long_task"),
            ToolCall(id="c2", name="other_task"),
        ]))
    ])
    store = InMemorySessionStore()
    session = await store.create_session("agent")
    runtime = AgentRuntime(provider, session_store=store)
    task = asyncio.create_task(
        runtime.run(
            Agent("agent", "Run tools.", tools=[long_task, other_task]),
            "Run both", session_id=session.id,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    history = await store.list_messages(session.id)
    assert [m.role for m in history] == ["user", "assistant", "tool", "tool"]
    assert [m.tool_call_id for m in history[-2:]] == ["c1", "c2"]
    assert "outcome is unknown" in (history[-2].content or "")
    assert "not started" in (history[-1].content or "")
    assert not never_executed
    assert next(iter(store._runs.values()))["status"] == "cancelled"
    events = await store.list_events(next(iter(store._runs)))
    interrupted = [event for event in events if event.type == "tool.interrupted"]
    assert [event.data["execution_state"] for event in interrupted] == [
        "unknown", "not_started"
    ]
    assert events[-1].type == "run.cancelled"


@pytest.mark.asyncio
async def test_completed_stream_closed_at_final_event_stays_completed():
    store = InMemorySessionStore()
    runtime = AgentRuntime(
        ScriptedProvider([ModelResponse(message=Message(role="assistant", content="Done"))]),
        session_store=store,
    )
    stream = runtime.run_stream(Agent("a", "Help."), "Hello")
    completed = None
    async for event in stream:
        if event.type == "run.completed":
            completed = event
            break
    assert completed is not None
    await stream.aclose()
    events = await store.list_events(completed.run_id)
    assert events[-1].type == "run.completed"
    assert [e.type for e in events].count("run.cancelled") == 0
    assert store._runs[completed.run_id]["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemorySessionStore, SQLiteSessionStore])
async def test_orphaned_history_requires_explicit_authorized_repair(factory, tmp_path):
    store = factory() if factory is InMemorySessionStore else factory(tmp_path / "s.db")
    session = await store.create_session(
        "agent", owner_scope="alice", memory_scope="private"
    )
    await store.append_message(session.id, Message(role="user", content="Earlier"))
    await store.append_message(session.id, Message(
        role="assistant",
        tool_calls=[ToolCall(id="a", name="one"), ToolCall(id="b", name="two")],
    ))
    await store.append_message(
        session.id, Message(role="tool", tool_call_id="a", name="one", content="ok")
    )
    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", content="Ready"))
    ])
    runtime = AgentRuntime(provider, session_store=store)
    agent = Agent("agent", "Helpful.")
    with pytest.raises(SessionRecoveryRequiredError):
        await runtime.run(
            agent, "Next", session_id=session.id,
            owner_scope="alice", memory_scope="private",
        )
    assert provider.requests == []
    assert [msg.role for msg in await store.list_messages(session.id)] == [
        "user", "assistant", "tool"
    ]
    with pytest.raises(SessionScopeError):
        await runtime.recover_session_tools(
            session.id, owner_scope="bob", memory_scope="private"
        )
    assert await runtime.recover_session_tools(
        session.id, owner_scope="alice", memory_scope="private"
    ) == 1
    assert await runtime.recover_session_tools(
        session.id, owner_scope="alice", memory_scope="private"
    ) == 0

    result = await runtime.run(
        agent, "Next", session_id=session.id,
        owner_scope="alice", memory_scope="private",
    )
    assert result.output == "Ready"
    history = await store.list_messages(session.id)
    assert [msg.role for msg in history] == [
        "user", "assistant", "tool", "tool", "user", "assistant"
    ]
    assert history[3].tool_call_id == "b"
    assert "Do not retry automatically" in (history[3].content or "")


@pytest.mark.asyncio
async def test_tool_call_limit_still_pairs_every_tool_result():
    @tool
    def first() -> int:
        """Return one."""
        return 1

    @tool
    def second() -> int:
        """Return two."""
        return 2

    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", tool_calls=[
            ToolCall(id="c1", name="first"),
            ToolCall(id="c2", name="second"),
        ])),
        ModelResponse(message=Message(role="assistant", content="done")),
        ModelResponse(message=Message(role="assistant", content="next")),
    ])
    runtime = AgentRuntime(provider, config=RuntimeConfig(max_tool_calls=1))
    agent = Agent("a", "Execute.", tools=[first, second])
    first_run = await runtime.run(agent, "Run")
    assert first_run.output == "done"
    history = await runtime.session_store.list_messages(first_run.session_id)
    assert [m.role for m in history] == [
        "user", "assistant", "tool", "tool", "assistant"
    ]
    assert [m.tool_call_id for m in history[2:4]] == ["c1", "c2"]
    assert "not executed" in (history[3].content or "")
    later = await runtime.run(agent, "Next", session_id=first_run.session_id)
    assert later.output == "next"


@pytest.mark.asyncio
async def test_duplicate_tool_call_ids_are_rejected_before_persist():
    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", tool_calls=[
            ToolCall(id="duplicate", name="first"),
            ToolCall(id="duplicate", name="second"),
        ]))
    ])
    store = InMemorySessionStore()
    runtime = AgentRuntime(provider, session_store=store)
    with pytest.raises(ProviderError, match="duplicate"):
        await runtime.run(Agent("a", "Help."), "Hello")
    session_id = next(iter(store._sessions))
    assert [message.role for message in await store.list_messages(session_id)] == [
        "user"
    ]


class WaitProvider(BaseModelProvider):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, request):
        self.started.set()
        await self.release.wait()
        return ModelResponse(message=Message(role="assistant", content="ok"))


@pytest.mark.asyncio
async def test_explicit_repair_rejected_while_runtime_session_active():
    store = InMemorySessionStore()
    session = await store.create_session("a")
    provider = WaitProvider()
    runtime = AgentRuntime(provider, session_store=store)
    task = asyncio.create_task(
        runtime.run(Agent("a", "Help."), "Work", session_id=session.id)
    )
    await asyncio.wait_for(provider.started.wait(), timeout=3)
    try:
        from elynt.core.exceptions import SessionBusyError

        with pytest.raises(SessionBusyError):
            await runtime.recover_session_tools(session.id)
    finally:
        provider.release.set()
        await task

@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemorySessionStore, SQLiteSessionStore])
async def test_explicit_recovery_marks_stale_run_records_failed(factory, tmp_path):
    store = factory() if factory is InMemorySessionStore else factory(tmp_path / "db.sqlite")
    session = await store.create_session("agent", owner_scope="alice")
    await store.start_run(session.id, "abandoned-run")
    await store.append_message(session.id, Message(
        role="assistant", tool_calls=[ToolCall(id="orphan", name="upload")]
    ))
    runtime = AgentRuntime(ScriptedProvider([]), session_store=store)
    assert await runtime.recover_session_tools(session.id, owner_scope="alice") == 1
    assert await runtime.recover_session_tools(session.id, owner_scope="alice") == 0
    if isinstance(store, InMemorySessionStore):
        assert store._runs["abandoned-run"]["status"] == "failed"
    else:
        import sqlite3

        with sqlite3.connect(store.path) as db:
            row = db.execute(
                "SELECT status, error FROM runs WHERE id = 'abandoned-run'"
            ).fetchone()
        assert row == ("failed", "Recovered after interruption.")
