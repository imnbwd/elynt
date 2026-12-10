from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import FrozenInstanceError, replace

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.models import Message, ModelRequest, ModelResponse, RunEvent
from elynt.models.base import BaseModelProvider
from elynt.runtime import AsyncEventExporter, EventBus
from elynt.runtime.config import RuntimeConfig as ConfigModule
from elynt.runtime.engine import RuntimeConfig as EngineModule
from elynt.sessions import InMemorySessionStore
from tests.conftest import ScriptedProvider


def test_runtime_config_compatibility_and_immutability():
    config = RuntimeConfig(max_steps=3)
    assert EngineModule is ConfigModule is RuntimeConfig
    with pytest.raises(FrozenInstanceError):
        config.max_steps = 5
    updated = replace(config, max_steps=5)
    assert updated.max_steps == 5
    assert config.max_steps == 3
    with pytest.raises(ValueError, match="max_steps"):
        replace(config, max_steps=0)


@pytest.mark.asyncio
async def test_runtime_rejects_rebinding_composed_dependencies():
    old_store = InMemorySessionStore()
    new_store = InMemorySessionStore()
    runtime = AgentRuntime(
        ScriptedProvider([ModelResponse(message=Message(role="assistant", content="ok"))]),
        session_store=old_store,
    )
    for name, replacement in [
        ("session_store", new_store),
        ("memory_store", object()),
        ("model", object()),
        ("context_builder", object()),
        ("config", RuntimeConfig(max_steps=2)),
        ("event_bus", EventBus()),
    ]:
        with pytest.raises(AttributeError, match="fixed after construction"):
            setattr(runtime, name, replacement)

    result = await runtime.run(Agent("a", "help"), "Hi")
    assert result.output == "ok"
    assert await old_store.list_messages(result.session_id)
    assert await new_store.list_messages(result.session_id) == []
    assert runtime._executor.session_store is runtime.session_store


class _BlockingProvider(BaseModelProvider):
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError("never finishes")


@pytest.mark.asyncio
async def test_compactor_cannot_change_while_run_is_active():
    provider = _BlockingProvider()
    runtime = AgentRuntime(provider)
    task = asyncio.create_task(runtime.run(Agent("a", "help"), "Hi"))
    await asyncio.wait_for(provider.started.wait(), timeout=2)
    try:
        with pytest.raises(RuntimeError, match="active"):
            runtime.compactor = None
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_async_exporter_drains_ordered_events_and_isolates_data():
    bus = EventBus()
    started = asyncio.Event()
    release = asyncio.Event()
    seen: list[int] = []

    async def slow_handler(event: RunEvent) -> None:
        if event.data["index"] == 1:
            started.set()
            await release.wait()
        seen.append(event.data["index"])

    async with AsyncEventExporter(
        slow_handler, max_queue_size=1, shutdown_timeout=1,
    ) as exporter:
        bus.subscribe(exporter)
        first = RunEvent(run_id="r", type="test", data={"index": 1})
        await bus.publish(first)
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.wait_for(
            bus.publish(RunEvent(run_id="r", type="test", data={"index": 2})),
            timeout=1,
        )
        await bus.publish(RunEvent(run_id="r", type="test", data={"index": 3}))
        assert exporter.dropped == 1
        release.set()
        await exporter.flush()
        bus.unsubscribe(exporter)
        assert seen == [1, 2]
        assert exporter.delivered == 2
        assert first.data["index"] == 1


@pytest.mark.asyncio
async def test_async_exporter_drop_oldest_and_handler_failure():
    started = asyncio.Event()
    release = asyncio.Event()
    seen: list[int] = []

    async def handler(event: RunEvent) -> None:
        if event.data["index"] == 1:
            started.set()
            await release.wait()
            raise RuntimeError("sensitive diagnostic text")
        seen.append(event.data["index"])

    exporter = AsyncEventExporter(handler, max_queue_size=1, overflow="drop_oldest")
    async with exporter:
        exporter(RunEvent(run_id="r", type="test", data={"index": 1}))
        await asyncio.wait_for(started.wait(), timeout=1)
        exporter(RunEvent(run_id="r", type="test", data={"index": 2}))
        exporter(RunEvent(run_id="r", type="test", data={"index": 3}))
        release.set()
        await exporter.flush()

    assert seen == [3]
    assert exporter.failed == 1
    assert exporter.delivered == 1
    assert exporter.dropped == 1


@pytest.mark.asyncio
async def test_async_exporter_closes_when_sink_is_stuck():
    started = asyncio.Event()

    async def hung_handler(event: RunEvent) -> None:
        started.set()
        await asyncio.Event().wait()

    exporter = AsyncEventExporter(hung_handler, max_queue_size=1, shutdown_timeout=0.02)
    await exporter.start()
    exporter(RunEvent(run_id="r", type="test", data={"index": 1}))
    await asyncio.wait_for(started.wait(), timeout=1)
    exporter(RunEvent(run_id="r", type="test", data={"index": 2}))
    await asyncio.wait_for(exporter.aclose(), timeout=1)
    assert exporter.dropped == 2
    assert exporter._worker is None
    with pytest.raises(RuntimeError, match="Start"):
        exporter(RunEvent(run_id="r", type="test"))


def test_async_exporter_rejects_unbounded_configuration():
    with pytest.raises(ValueError, match="max_queue_size"):
        AsyncEventExporter(lambda _: None, max_queue_size=0)
    with pytest.raises(ValueError, match="overflow"):
        AsyncEventExporter(lambda _: None, overflow="infinite")
    with pytest.raises(ValueError, match="shutdown_timeout"):
        AsyncEventExporter(lambda _: None, shutdown_timeout=0)


@pytest.mark.asyncio
async def test_async_exporter_offloads_sync_handler_from_event_loop():
    started = threading.Event()
    observed: list[int] = []

    def blocking_handler(event: RunEvent) -> None:
        started.set()
        time.sleep(0.15)
        observed.append(event.data["index"])

    async with AsyncEventExporter(blocking_handler, shutdown_timeout=1) as exporter:
        exporter(RunEvent(run_id="r", type="test", data={"index": 1}))
        assert await asyncio.to_thread(started.wait, 1)
        # With a blocking handler on the event loop, this would miss its
        # deadline even though the sleep itself is only five milliseconds.
        await asyncio.wait_for(asyncio.sleep(0.005), timeout=0.09)
        await exporter.flush()

    assert observed == [1]
    assert exporter.delivered == 1


@pytest.mark.asyncio
async def test_async_exporter_shutdown_bounds_cancellation_cleanup():
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_cleanup_handler(event: RunEvent) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            # Simulate an exporter which waits for unavailable services
            # even after receiving cancellation.
            await release.wait()

    exporter = AsyncEventExporter(
        slow_cleanup_handler, max_queue_size=1, shutdown_timeout=0.02
    )
    await exporter.start()
    exporter(RunEvent(run_id="r", type="test", data={"index": 1}))
    await asyncio.wait_for(started.wait(), timeout=1)

    await asyncio.wait_for(exporter.aclose(), timeout=0.12)
    assert exporter._worker is None
    release.set()
    # Let the deliberately delayed handler settle without leaving a test task.
    await asyncio.sleep(0.01)
