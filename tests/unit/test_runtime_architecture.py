from __future__ import annotations

import asyncio
import sqlite3
from decimal import Decimal

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.exceptions import RunTimeoutError, SessionRecoveryRequiredError
from elynt.core.models import Message, ModelRequest, ModelResponse, RunEvent, ToolCall, Usage
from elynt.memory.sqlite import SQLiteMemoryStore
from elynt.models.base import BaseModelProvider
from elynt.observability import RunMetricsRecorder, StaticCostCalculator, TokenPrices
from elynt.runtime.events import EventBus
from elynt.runtime.run_executor import RunExecutor
from elynt.runtime.summarization import SummaryObservation
from elynt.sessions import InMemorySessionStore, InMemorySummaryStore, SQLiteSummaryStore
from tests.conftest import ScriptedProvider


class BlockingProvider(BaseModelProvider):
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


@pytest.mark.asyncio
async def test_slow_stream_consumer_does_not_consume_run_timeout():
    runtime = AgentRuntime(
        ScriptedProvider([ModelResponse(message=Message(role="assistant", content="Done"))]),
        config=RuntimeConfig(timeout=0.05, stream_buffer_size=16),
    )
    received = []
    async for event in runtime.run_stream(Agent("a", "Help."), "Hello"):
        received.append(event.type)
        await asyncio.sleep(0.02)

    assert received[-1] == "run.completed"


@pytest.mark.asyncio
async def test_closing_stream_cancels_execution_and_releases_session():
    provider = BlockingProvider()
    store = InMemorySessionStore()
    runtime = AgentRuntime(provider, session_store=store)
    stream = runtime.run_stream(Agent("a", "Help."), "Hello")

    started_event = await anext(stream)
    await asyncio.wait_for(provider.started.wait(), timeout=3)
    await stream.aclose()

    assert runtime._active_sessions == set()
    assert store._runs[started_event.run_id]["status"] == "cancelled"


@pytest.mark.asyncio
async def test_recovery_rejects_orphaned_calls_followed_by_user_message():
    store = InMemorySessionStore()
    session = await store.create_session("agent")
    await store.append_message(session.id, Message(role="user", content="First"))
    await store.append_message(
        session.id,
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="call-1", name="write_file")],
        ),
    )
    await store.append_message(session.id, Message(role="user", content="Second"))

    runtime = AgentRuntime(ScriptedProvider([]), session_store=store)
    with pytest.raises(SessionRecoveryRequiredError, match="malformed"):
        await runtime.recover_session_tools(session.id)

    history = await store.list_messages(session.id)
    assert [message.role for message in history] == ["user", "assistant", "user"]


@pytest.mark.asyncio
async def test_inmemory_session_store_isolates_messages_and_events():
    store = InMemorySessionStore()
    session = await store.create_session("agent")
    message = Message(
        role="assistant",
        tool_calls=[
            ToolCall(id="call-1", name="tool", arguments={"nested": {"value": 1}})
        ],
    )
    await store.append_message(session.id, message)
    message.tool_calls[0].arguments["nested"]["value"] = 2

    first_read = await store.list_messages(session.id)
    assert first_read[0].tool_calls[0].arguments["nested"]["value"] == 1
    first_read[0].tool_calls[0].arguments["nested"]["value"] = 3
    second_read = await store.list_messages(session.id)
    assert second_read[0].tool_calls[0].arguments["nested"]["value"] == 1

    event = RunEvent(type="custom", run_id="run", data={"nested": {"value": 1}})
    await store.append_event(event)
    event.data["nested"]["value"] = 2
    event_read = await store.list_events("run")
    assert event_read[0].data["nested"]["value"] == 1
    event_read[0].data["nested"]["value"] = 3
    assert (await store.list_events("run"))[0].data["nested"]["value"] == 1


@pytest.mark.asyncio
async def test_event_subscribers_receive_independent_snapshots():
    bus = EventBus()
    observed = []

    def mutate(event: RunEvent) -> None:
        event.data["nested"]["value"] = 99

    def observe(event: RunEvent) -> None:
        observed.append(event.data["nested"]["value"])

    bus.subscribe(mutate)
    bus.subscribe(observe)
    original = RunEvent(type="custom", run_id="run", data={"nested": {"value": 1}})
    await bus.publish(original)

    assert observed == [1]
    assert original.data["nested"]["value"] == 1


@pytest.mark.asyncio
async def test_concurrent_sqlite_memory_migrations_are_serialized(tmp_path):
    path = tmp_path / "legacy-memory.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, "
            "payload TEXT NOT NULL, created_at TEXT NOT NULL)"
        )

    first, second = SQLiteMemoryStore(path), SQLiteMemoryStore(path)
    await asyncio.gather(first.initialize(), second.initialize())

    with sqlite3.connect(path) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(memories)")}
    assert "scope" in columns


@pytest.mark.asyncio
async def test_concurrent_sqlite_summary_migrations_are_serialized(tmp_path):
    path = tmp_path / "legacy-summary.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE context_summaries (session_id TEXT PRIMARY KEY, "
            "covered_messages INTEGER NOT NULL, summary TEXT NOT NULL)"
        )

    first, second = SQLiteSummaryStore(path), SQLiteSummaryStore(path)
    await asyncio.gather(first.initialize(), second.initialize())

    with sqlite3.connect(path) as db:
        columns = {
            row[1] for row in db.execute("PRAGMA table_info(context_summaries)")
        }
    assert "owner_scope" in columns


class _BlockingCompactor:
    def __init__(self) -> None:
        self.store = InMemorySummaryStore()
        self.started = asyncio.Event()

    async def compact(self, messages, **kwargs):
        callback = kwargs["on_summary_call"]
        callback(
            SummaryObservation(
                duration_ms=2.0,
                model="summary-model",
                usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
                success=True,
            )
        )
        self.started.set()
        await asyncio.Event().wait()


class _UnusedSummarizer:
    async def summarize(self, messages, previous_summary):
        return "unused"


class _RaisingCostCalculator:
    def estimate_usd(self, model, usage):
        raise RuntimeError("rate lookup unavailable")


@pytest.mark.asyncio
async def test_cost_calculator_failure_does_not_fail_agent_run():
    provider = ScriptedProvider([
        ModelResponse(
            message=Message(role="assistant", content="Still completed"),
            usage=Usage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
        )
    ])
    result = await AgentRuntime(
        provider, cost_calculator=_RaisingCostCalculator()
    ).run(Agent("a", "Help."), "Hello")

    assert result.output == "Still completed"
    assert result.metrics.usage_complete is True
    assert result.metrics.model_cost_usd is None
    assert result.metrics.total_cost_usd is None


@pytest.mark.asyncio
async def test_summary_metrics_are_recorded_before_cancellation():
    recorder = RunMetricsRecorder()
    bus = EventBus()
    bus.subscribe(recorder)
    runtime = AgentRuntime(
        ScriptedProvider([]),
        event_bus=bus,
        summarizer=_UnusedSummarizer(),
        summary_store=InMemorySummaryStore(),
        token_estimator=type(
            "LargeEstimator", (), {"estimate": lambda self, messages, tools: 1000}
        )(),
        cost_calculator=StaticCostCalculator(
            {"summary-model": TokenPrices(Decimal("1"), Decimal("4"))}
        ),
        config=RuntimeConfig(
            max_context_tokens=100,
            max_tokens=10,
            summary_trigger_ratio=0.5,
        ),
    )
    compactor = _BlockingCompactor()
    runtime.compactor = compactor

    task = asyncio.create_task(runtime.run(Agent("a", "Help."), "Hello"))
    await asyncio.wait_for(compactor.started.wait(), timeout=3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(recorder._metrics) == 1
    metrics = next(iter(recorder._metrics.values()))
    assert metrics.summary_calls == 1
    assert metrics.summary_usage.total_tokens == 5
    assert metrics.summary_cost_usd == Decimal("0.000011")
    assert metrics.total_cost_usd == Decimal("0.000011")


@pytest.mark.asyncio
async def test_stream_backpressure_timeout_is_reported_as_run_timeout():
    store = InMemorySessionStore()
    runtime = AgentRuntime(
        ScriptedProvider([
            ModelResponse(message=Message(role="assistant", content="Done"))
        ]),
        session_store=store,
        config=RuntimeConfig(timeout=0.05, stream_buffer_size=1),
    )
    stream = runtime.run_stream(Agent("a", "Help."), "Hello")
    started = await anext(stream)

    # Leave the bounded queue full while the runtime is still producing events.
    await asyncio.sleep(0.1)

    async def drain():
        async for _ in stream:
            pass

    with pytest.raises(RunTimeoutError):
        await drain()

    assert store._runs[started.run_id]["status"] == "failed"
    events = await store.list_events(started.run_id)
    assert events[-1].type == "run.failed"


def test_runtime_composes_a_dedicated_run_executor():
    runtime = AgentRuntime(ScriptedProvider([]))

    assert isinstance(runtime._executor, RunExecutor)
    assert runtime._executor.session_store is runtime.session_store
    assert runtime._executor.context_builder is runtime.context_builder
    assert runtime._executor._active_sessions is runtime._active_sessions
