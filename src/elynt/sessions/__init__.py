"""Session and summary protocols; SQLite adapters are loaded on demand."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

from elynt.sessions.base import InMemorySessionStore, SessionStore
from elynt.sessions.summary import (
    InMemorySummaryStore,
    SummaryCheckpoint,
    SummaryStore,
)

if TYPE_CHECKING:
    from elynt.sessions.sqlite import SQLiteSessionStore as SQLiteSessionStore
    from elynt.sessions.sqlite_summary import SQLiteSummaryStore as SQLiteSummaryStore


def __getattr__(name: str) -> Any:
    if name == "SQLiteSessionStore":
        from elynt.sessions.sqlite import SQLiteSessionStore

        return SQLiteSessionStore
    if name == "SQLiteSummaryStore":
        from elynt.sessions.sqlite_summary import SQLiteSummaryStore

        return SQLiteSummaryStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "InMemorySessionStore",
    "SessionStore",
    "SummaryStore",
    "SummaryCheckpoint",
    "InMemorySummaryStore",
]

# Star imports expose only installed adapters, without importing SQLite.
# Named SQLite imports remain lazy and report the missing extra explicitly.
if find_spec("aiosqlite") is not None:
    __all__.extend(["SQLiteSessionStore", "SQLiteSummaryStore"])
