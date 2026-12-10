"""Existing SQLite import paths remain stable after moving the summary adapter."""

from __future__ import annotations


def test_sqlite_legacy_and_package_exports_match():
    from elynt.memory import SQLiteMemoryStore
    from elynt.memory.sqlite import SQLiteMemoryStore as DirectMemory
    from elynt.sessions import SQLiteSessionStore, SQLiteSummaryStore
    from elynt.sessions.sqlite import SQLiteSessionStore as DirectSession
    from elynt.sessions.sqlite_summary import SQLiteSummaryStore as DirectSummary
    from elynt.sessions.summary import SQLiteSummaryStore as LegacySummary

    assert SQLiteMemoryStore is DirectMemory
    assert SQLiteSessionStore is DirectSession
    assert SQLiteSummaryStore is DirectSummary
    assert SQLiteSummaryStore is LegacySummary


def test_default_stores_are_inmemory():
    from elynt import AgentRuntime
    from elynt.memory import InMemoryMemoryStore
    from elynt.sessions import InMemorySessionStore
    from tests.conftest import ScriptedProvider

    runtime = AgentRuntime(ScriptedProvider([]))
    assert isinstance(runtime.session_store, InMemorySessionStore)
    assert isinstance(runtime.memory_store, InMemoryMemoryStore)


def test_wildcard_imports_expose_sqlite_when_extra_is_installed():
    memory: dict[str, object] = {}
    sessions: dict[str, object] = {}
    summary: dict[str, object] = {}
    exec("from elynt.memory import *", memory)
    exec("from elynt.sessions import *", sessions)
    exec("from elynt.sessions.summary import *", summary)

    from elynt.memory import InMemoryMemoryStore, SQLiteMemoryStore
    from elynt.sessions import InMemorySessionStore, SQLiteSessionStore, SQLiteSummaryStore

    assert memory["InMemoryMemoryStore"] is InMemoryMemoryStore
    assert memory["SQLiteMemoryStore"] is SQLiteMemoryStore
    assert sessions["InMemorySessionStore"] is InMemorySessionStore
    assert sessions["SQLiteSessionStore"] is SQLiteSessionStore
    assert sessions["SQLiteSummaryStore"] is SQLiteSummaryStore
    assert summary["SQLiteSummaryStore"] is SQLiteSummaryStore
