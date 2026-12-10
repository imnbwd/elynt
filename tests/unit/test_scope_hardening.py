from __future__ import annotations

import json
import sqlite3

import pytest

from elynt import Agent, AgentRuntime
from elynt.core.exceptions import SessionScopeError
from elynt.core.models import Memory, Message, ModelResponse
from elynt.memory import InMemoryMemoryStore, SQLiteMemoryStore
from elynt.sessions import (
    InMemorySessionStore,
    InMemorySummaryStore,
    SQLiteSessionStore,
    SQLiteSummaryStore,
    SummaryCheckpoint,
)
from tests.conftest import ScriptedProvider


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemorySessionStore, SQLiteSessionStore])
async def test_session_owner_scope_fails_before_any_history_mutation(
    factory, tmp_path
):
    store = factory() if factory is InMemorySessionStore else factory(tmp_path / "s.db")
    session = await store.create_session(
        "agent", owner_scope="alice", memory_scope="private-alice"
    )
    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", content="Safe"))
    ])
    runtime = AgentRuntime(provider, session_store=store)
    agent = Agent("agent", "Helpful", memory=True)
    for owner, memory_scope in (
        ("bob", "private-alice"),
        (None, "private-alice"),
        ("alice", "private-bob"),
        ("alice", None),
    ):
        if memory_scope is None:
            with pytest.raises(ValueError, match="memory_scope"):
                await runtime.run(
                    agent, "intrusion", session_id=session.id,
                    owner_scope=owner, memory_scope=memory_scope,
                )
        else:
            with pytest.raises(SessionScopeError):
                await runtime.run(
                    agent, "intrusion", session_id=session.id,
                    owner_scope=owner, memory_scope=memory_scope,
                )
    assert await store.list_messages(session.id) == []
    assert provider.requests == []
    success = await runtime.run(
        agent, "authorized", session_id=session.id,
        owner_scope="alice", memory_scope="private-alice",
    )
    assert success.output == "Safe"


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemorySessionStore, SQLiteSessionStore])
async def test_session_id_collision_never_overwrites_existing_session(factory, tmp_path):
    store = factory() if factory is InMemorySessionStore else factory(tmp_path / "s.db")
    first = await store.create_session("agent", session_id="known")
    with pytest.raises(ValueError):
        await store.create_session("agent", session_id="known", owner_scope="alice")
    assert (await store.get_session(first.id)).owner_scope is None


@pytest.mark.asyncio
async def test_new_owned_session_survives_restart_and_owner_mismatch_fails(tmp_path):
    path = tmp_path / "owned.db"
    initial = SQLiteSessionStore(path)
    runtime = AgentRuntime(
        ScriptedProvider([ModelResponse(message=Message(role="assistant", content="Hi"))]),
        session_store=initial,
    )
    first = await runtime.run(Agent("agent", "Helpful"), "Hello", owner_scope="alice")
    again = SQLiteSessionStore(path)
    stored = await again.get_session(first.session_id)
    assert stored is not None and stored.owner_scope == "alice"
    probe = ScriptedProvider([ModelResponse(message=Message(role="assistant", content="No"))])
    other = AgentRuntime(probe, session_store=again)
    with pytest.raises(SessionScopeError):
        await other.run(Agent("agent", "Helpful"), "Hi", session_id=first.session_id)
    assert probe.requests == []


@pytest.mark.asyncio
async def test_legacy_session_is_unscoped_and_cannot_be_claimed_implicitly(tmp_path):
    path = tmp_path / "legacy.db"
    store = SQLiteSessionStore(path)
    session = await store.create_session("agent")
    # Simulate a record from before the new Session fields existed.
    payload = session.model_dump()
    payload.pop("owner_scope")
    payload.pop("memory_scope")
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE sessions SET payload=? WHERE id=?",
            (json.dumps(payload, default=str), session.id),
        )
    legacy = await store.get_session(session.id)
    assert legacy is not None and legacy.owner_scope is None
    runtime = AgentRuntime(
        ScriptedProvider([ModelResponse(message=Message(role="assistant", content="ok"))]),
        session_store=store,
    )
    with pytest.raises(SessionScopeError):
        await runtime.run(Agent("agent", "Helpful"), "Hello",
                          session_id=session.id, owner_scope="alice")
    valid = await runtime.run(Agent("agent", "Helpful"), "Hello", session_id=session.id)
    assert valid.output == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemoryMemoryStore, SQLiteMemoryStore])
async def test_memory_upsert_rejects_cross_scope_reassignment(factory, tmp_path):
    store = factory() if factory is InMemoryMemoryStore else factory(tmp_path / "m.db")
    existing = Memory(id="memory-1", scope="alice", content="private secret")
    await store.save(existing)
    with pytest.raises(ValueError, match="scope"):
        await store.save(
            Memory(id=existing.id, scope="bob", content="overwrite attempt")
        )
    assert [m.content for m in await store.search("private", scope="alice")] == [
        "private secret"
    ]
    assert await store.search("overwrite", scope="bob") == []
    await store.save(Memory(id="memory-1", scope="alice", content="legitimate update"))
    assert [m.content for m in await store.search("legitimate", scope="alice")] == [
        "legitimate update"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemorySummaryStore, SQLiteSummaryStore])
async def test_summary_store_prevents_owner_switch(factory, tmp_path):
    store = factory() if factory is InMemorySummaryStore else factory(tmp_path / "d.db")
    await store.save(
        SummaryCheckpoint(session_id="s", covered_messages=2, summary="alice",
                          owner_scope="alice")
    )
    with pytest.raises(ValueError, match="owner"):
        await store.save(
            SummaryCheckpoint(session_id="s", covered_messages=5, summary="bob",
                              owner_scope="bob")
        )
    checkpoint = await store.get("s")
    assert checkpoint is not None
    assert checkpoint.summary == "alice" and checkpoint.owner_scope == "alice"


@pytest.mark.asyncio
async def test_existing_sqlite_summary_table_is_migrated(tmp_path):
    path = tmp_path / "summaries.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE context_summaries (session_id TEXT PRIMARY KEY, "
            "covered_messages INTEGER NOT NULL, summary TEXT NOT NULL)"
        )
        db.execute("INSERT INTO context_summaries VALUES ('old', 2, 'old summary')")
    store = SQLiteSummaryStore(path)
    checkpoint = await store.get("old")
    assert checkpoint is not None and checkpoint.owner_scope is None
    await store.save(
        SummaryCheckpoint(session_id="owned", covered_messages=1,
                          summary="private", owner_scope="alice")
    )
    assert (await SQLiteSummaryStore(path).get("owned")).owner_scope == "alice"

@pytest.mark.asyncio
async def test_inmemory_store_returned_models_cannot_mutate_scope():
    store = InMemorySessionStore()
    session = await store.create_session("agent", owner_scope="alice", memory_scope="one")
    with pytest.raises((ValueError, TypeError)):
        session.owner_scope = "bob"
    session.metadata["modified"] = True
    loaded = await store.get_session(session.id)
    assert loaded is not None
    assert loaded.owner_scope == "alice" and loaded.memory_scope == "one"
    assert loaded.metadata == {}

    memories = InMemoryMemoryStore()
    memory = Memory(id="stable", scope="alice", content="private")
    await memories.save(memory)
    memory.scope = "bob"
    selected = await memories.search("private", scope="alice")
    assert len(selected) == 1 and selected[0].scope == "alice"
    selected[0].scope = "bob"
    assert [m.scope for m in await memories.search("private", scope="alice")] == ["alice"]
    assert await memories.search("private", scope="bob") == []
