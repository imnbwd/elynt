"""Memory protocols and in-memory defaults; SQLite is optional."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

from elynt.memory.base import InMemoryMemoryStore, MemoryStore
from elynt.memory.ranking import LexicalMemoryRanker, MemoryRanker

if TYPE_CHECKING:
    from elynt.memory.sqlite import SQLiteMemoryStore as SQLiteMemoryStore


def __getattr__(name: str) -> Any:
    if name == "SQLiteMemoryStore":
        from elynt.memory.sqlite import SQLiteMemoryStore

        return SQLiteMemoryStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "InMemoryMemoryStore",
    "MemoryStore",
    "MemoryRanker",
    "LexicalMemoryRanker",
]

# Keep explicit SQLite imports lazy; wildcard exports reflect installed extras.
if find_spec("aiosqlite") is not None:
    __all__.append("SQLiteMemoryStore")
