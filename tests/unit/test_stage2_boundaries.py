"""Stage 2 regression coverage: total timeout, lexical bounds, provider streams."""

from __future__ import annotations

import asyncio

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.exceptions import ProviderError, RunTimeoutError
from elynt.core.models import Memory, Message, ModelResponse, ModelStreamEvent
from elynt.memory import InMemoryMemoryStore, SQLiteMemoryStore
from elynt.memory.ranking import query_terms
from elynt.models.base import BaseModelProvider
from elynt.sessions import InMemorySessionStore
from tests.conftest import ScriptedProvider


class SlowSessionStore(InMemorySessionStore):
    delay_lookup = False
    block_after_start = False

    async def get_session(self, session_id: str):
        if self.delay_lookup:
            await asyncio.sleep(0.2)
        return await super().get_session(session_id)

    async def start_run(self, session_id: str, run_id: str) -> None:
        await super().start_run(session_id, run_id)
        if self.block_after_start:
            await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_total_timeout_includes_session_lookup_before_any_run_started():
    store = SlowSessionStore()
    session = await store.create_session("agent")
    store.delay_lookup = True
    runtime = AgentRuntime(
        ScriptedProvider([ModelResponse(message=Message(role="assistant", content="ok"))]),
        session_store=store,
        config=RuntimeConfig(timeout=0.04),
    )
    with pytest.raises(RunTimeoutError):
        await runtime.run(Agent("agent", "Help"), "hello", session_id=session.id)
    assert store._runs == {}
    assert await store.list_messages(session.id) == []
    assert not runtime._active_sessions


@pytest.mark.asyncio
async def test_timeout_after_start_record_commit_marks_failed_and_releases_guard():
    store = SlowSessionStore()
    session = await store.create_session("agent")
    store.block_after_start = True
    runtime = AgentRuntime(
        ScriptedProvider([ModelResponse(message=Message(role="assistant", content="ok"))]),
        session_store=store,
        config=RuntimeConfig(timeout=0.04),
    )
    with pytest.raises(RunTimeoutError):
        await runtime.run(Agent("agent", "Help"), "hello", session_id=session.id)
    assert len(store._runs) == 1
    assert next(iter(store._runs.values()))["status"] == "failed"
    assert not runtime._active_sessions
    store.block_after_start = False
    assert (await runtime.run(
        Agent("agent", "Help"), "again", session_id=session.id
    )).output == "ok"


class DelayedModel(BaseModelProvider):
    async def complete(self, request):
        await asyncio.sleep(0.5)
        return ModelResponse(message=Message(role="assistant", content="late"))


class SlightlySlowSessionStore(InMemorySessionStore):
    async def get_session(self, session_id: str):
        await asyncio.sleep(0.01)
        return await super().get_session(session_id)


@pytest.mark.asyncio
async def test_session_preparation_uses_same_budget_as_model_execution():
    store = SlightlySlowSessionStore()
    session = await store.create_session("agent")
    runtime = AgentRuntime(
        DelayedModel(), session_store=store, config=RuntimeConfig(timeout=0.15)
    )
    with pytest.raises(RunTimeoutError):
        await runtime.run(Agent("agent", "Help"), "hello", session_id=session.id)
    assert next(iter(store._runs.values()))["status"] == "failed"
    assert not runtime._active_sessions


@pytest.mark.asyncio
async def test_long_lexical_queries_are_bounded_and_consistent_across_stores(tmp_path):
    query = " ".join(f"term{i}" for i in range(300)) + " " + "中文" * 10000
    terms = query_terms(query)
    assert len(terms) == 64
    assert terms[0] == "term0"
    assert terms[-1] == "term63"
    assert len(query_terms("中文" * 10000)) <= 64

    record = Memory(scope="project", content="term63")
    stores = [InMemoryMemoryStore(), SQLiteMemoryStore(tmp_path / "memory.db")]
    for store in stores:
        await store.save(record)
        results = await store.search(query, scope="project")
        assert [item.id for item in results] == [record.id]


class ScriptedStreamProvider(BaseModelProvider):
    def __init__(self, events: list[ModelStreamEvent]) -> None:
        self.events = events

    async def complete(self, request):
        raise AssertionError("stream() must be used")

    async def stream(self, request):
        for event in self.events:
            yield event


def final(role: str = "assistant") -> ModelStreamEvent:
    return ModelStreamEvent(
        kind="response",
        response=ModelResponse(message=Message(role=role, content="ok")),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("events", [
    [final("user")],
    [final(), final()],
    [final(), ModelStreamEvent(kind="text_delta", delta="late")],
    [ModelStreamEvent(kind="response", response=None)],
    [ModelStreamEvent(kind="text_delta", delta="partial")],
])
async def test_invalid_provider_stream_is_rejected_without_persisting_response(events):
    store = InMemorySessionStore()
    runtime = AgentRuntime(ScriptedStreamProvider(events), session_store=store)
    with pytest.raises(ProviderError):
        await runtime.run(Agent("agent", "Help"), "hello")
    session = next(iter(store._sessions.values()))
    assert [m.role for m in await store.list_messages(session.id)] == ["user"]
    assert next(iter(store._runs.values()))["status"] == "failed"


@pytest.mark.asyncio
async def test_valid_provider_stream_still_completes():
    provider = ScriptedStreamProvider([
        ModelStreamEvent(kind="text_delta", delta="hello"),
        final(),
    ])
    assert (await AgentRuntime(provider).run(
        Agent("agent", "Help"), "hello"
    )).output == "ok"
