import pytest

from elynt.core.models import Memory, Message
from elynt.memory import SQLiteMemoryStore
from elynt.sessions import SQLiteSessionStore


@pytest.mark.asyncio
async def test_sqlite_memory_store_round_trip(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    memory = Memory(content="The service uses Python and SQLite.", scope="alice")
    await store.save(memory)

    results = await store.search("Python SQLite", scope="alice")
    assert len(results) == 1
    assert results[0].id == memory.id
    assert await store.delete(memory.id, scope="alice") is True
    assert await store.search("Python", scope="alice") == []


@pytest.mark.asyncio
async def test_sqlite_session_store_round_trip(tmp_path):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    session = await store.create_session("assistant")
    await store.append_message(session.id, Message(role="user", content="Hello"))

    restored = await store.get_session(session.id)
    messages = await store.list_messages(session.id)
    assert restored is not None
    assert restored.agent_name == "assistant"
    assert messages[0].content == "Hello"


@pytest.mark.asyncio
async def test_memory_scope_isolation_and_scoped_delete(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    alice = Memory(content="Shared keyword", scope="alice")
    bob = Memory(content="Shared keyword", scope="bob")
    await store.save(alice)
    await store.save(bob)

    assert [m.id for m in await store.search("Shared", scope="alice")] == [alice.id]
    assert [m.id for m in await store.search("Shared", scope="bob")] == [bob.id]
    assert await store.delete(bob.id, scope="alice") is False
    assert await store.delete(bob.id, scope="bob") is True
    assert [m.id for m in await store.search("Shared", scope="alice")] == [alice.id]


@pytest.mark.asyncio
async def test_sqlite_paths_expand_home(tmp_path, monkeypatch):
    # POSIX uses HOME; Windows uses USERPROFILE for Path.expanduser().
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    sessions = SQLiteSessionStore("~/elynt-data/sessions.db")
    memories = SQLiteMemoryStore("~/elynt-data/memory.db")

    session = await sessions.create_session("assistant")
    assert (tmp_path / "elynt-data/sessions.db").exists()
    await memories.save(Memory(content="Test", scope="alice"))
    assert (tmp_path / "elynt-data/memory.db").exists()
    assert (await sessions.get_session(session.id)) is not None


@pytest.mark.asyncio
async def test_existing_memory_database_migrates_to_legacy_scope(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    old = Memory(content="Old note")
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL, "
            "payload TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO memories VALUES (?, ?, ?, ?)",
            (old.id, old.content, old.model_dump_json(), old.created_at.isoformat()),
        )

    store = SQLiteMemoryStore(path)
    assert await store.search("Old", scope="alice") == []
    assert [m.id for m in await store.search("Old", scope="__legacy__")] == [old.id]
