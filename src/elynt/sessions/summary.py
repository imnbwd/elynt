"""Optional persistent conversation summary checkpoints.

Summary checkpoints do not delete or rewrite the original session messages.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel, Field


class SummaryCheckpoint(BaseModel):
    session_id: str
    covered_messages: int = Field(ge=1)
    summary: str = Field(min_length=1)
    owner_scope: str | None = None


class SummaryStore(Protocol):
    async def get(self, session_id: str) -> SummaryCheckpoint | None: ...

    async def save(self, checkpoint: SummaryCheckpoint) -> None: ...


class InMemorySummaryStore:
    def __init__(self) -> None:
        self._items: dict[str, SummaryCheckpoint] = {}

    async def get(self, session_id: str) -> SummaryCheckpoint | None:
        item = self._items.get(session_id)
        return item.model_copy(deep=True) if item else None

    async def save(self, checkpoint: SummaryCheckpoint) -> None:
        previous = self._items.get(checkpoint.session_id)
        if previous is not None:
            if previous.owner_scope != checkpoint.owner_scope:
                raise ValueError("Cannot change owner of an existing summary.")
            if previous.covered_messages > checkpoint.covered_messages:
                return
        self._items[checkpoint.session_id] = checkpoint.model_copy(deep=True)


if TYPE_CHECKING:
    from elynt.sessions.sqlite_summary import SQLiteSummaryStore as SQLiteSummaryStore


def __getattr__(name: str) -> Any:
    """Keep the legacy import path without eagerly loading SQLite."""
    if name == "SQLiteSummaryStore":
        from elynt.sessions.sqlite_summary import SQLiteSummaryStore

        return SQLiteSummaryStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["SummaryCheckpoint", "SummaryStore", "InMemorySummaryStore"]
if find_spec("aiosqlite") is not None:
    __all__.append("SQLiteSummaryStore")
