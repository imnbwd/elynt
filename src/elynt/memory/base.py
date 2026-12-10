from __future__ import annotations

from typing import Protocol, runtime_checkable

from elynt.core.models import Memory
from elynt.memory.ranking import LexicalMemoryRanker, MemoryRanker, rank_memories


@runtime_checkable
class MemoryStore(Protocol):
    async def save(self, memory: Memory) -> None: ...

    async def search(
        self, query: str, limit: int = 5, *, scope: str
    ) -> list[Memory]: ...

    async def delete(self, memory_id: str, *, scope: str) -> bool: ...


class InMemoryMemoryStore:
    def __init__(self, ranker: MemoryRanker | None = None) -> None:
        self._items: dict[str, Memory] = {}
        self.ranker = ranker if ranker is not None else LexicalMemoryRanker()

    async def save(self, memory: Memory) -> None:
        existing = self._items.get(memory.id)
        if existing is not None and existing.scope != memory.scope:
            raise ValueError("Cannot change scope of an existing memory.")
        self._items[memory.id] = memory.model_copy(deep=True)

    async def search(
        self, query: str, limit: int = 5, *, scope: str
    ) -> list[Memory]:
        if not scope.strip():
            raise ValueError("Memory scope must not be empty.")
        items = [item for item in self._items.values() if item.scope == scope]
        return [
            item.model_copy(deep=True)
            for item in rank_memories(query, items, limit, self.ranker)
        ]

    async def delete(self, memory_id: str, *, scope: str) -> bool:
        if not scope.strip():
            raise ValueError("Memory scope must not be empty.")
        item = self._items.get(memory_id)
        if item is None or item.scope != scope:
            return False
        del self._items[memory_id]
        return True
