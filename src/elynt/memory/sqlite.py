from __future__ import annotations

import asyncio
from pathlib import Path

try:
    import aiosqlite
except ModuleNotFoundError as exc:
    if exc.name != "aiosqlite":
        raise
    raise ImportError(
        "SQLite storage requires the optional 'sqlite' dependency. "
        'Install with: pip install "elynt[sqlite]"'
    ) from exc

from elynt.core.models import Memory
from elynt.memory.ranking import (
    LexicalMemoryRanker,
    MemoryRanker,
    query_terms,
    rank_memories,
)


class SQLiteMemoryStore:
    """Scope-isolated, relevance-ranked lexical retrieval without vector dependencies."""

    def __init__(
        self,
        path: str | Path = "elynt.db",
        *,
        ranker: MemoryRanker | None = None,
        max_candidates: int = 2000,
    ) -> None:
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive.")
        self.path = str(Path(path).expanduser().resolve())
        self.ranker = ranker if ranker is not None else LexicalMemoryRanker()
        self.max_candidates = max_candidates
        self._initialized = False
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._initialized:
            return
        async with self._lock:
            if self._initialized:
                return
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self.path) as db:
                # Serialize migrations across store instances and processes.
                await db.execute("BEGIN IMMEDIATE")
                await db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memories (
                        id TEXT PRIMARY KEY,
                        scope TEXT NOT NULL DEFAULT '__legacy__',
                        content TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                async with db.execute("PRAGMA table_info(memories)") as cursor:
                    columns = {row[1] for row in await cursor.fetchall()}
                if "scope" not in columns:
                    await db.execute(
                        "ALTER TABLE memories ADD COLUMN scope TEXT NOT NULL "
                        "DEFAULT '__legacy__'"
                    )
                await db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memories_scope_created "
                    "ON memories(scope, created_at)"
                )
                await db.commit()
            self._initialized = True

    async def save(self, memory: Memory) -> None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            cursor = await db.execute(
                """
                INSERT INTO memories(id, scope, content, payload, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    content = excluded.content,
                    payload = excluded.payload,
                    created_at = excluded.created_at
                WHERE memories.scope = excluded.scope
                """,
                (
                    memory.id,
                    memory.scope,
                    memory.content,
                    memory.model_dump_json(),
                    memory.created_at.isoformat(),
                ),
            )
            if cursor.rowcount == 0:
                raise ValueError("Cannot change scope of an existing memory.")
            await db.commit()

    async def search(
        self, query: str, limit: int = 5, *, scope: str
    ) -> list[Memory]:
        if not scope.strip():
            raise ValueError("Memory scope must not be empty.")
        if limit <= 0:
            return []
        await self.initialize()
        terms = query_terms(query)
        sql = "SELECT payload FROM memories WHERE scope = ?"
        parameters: list[str | int] = [scope]
        if terms:
            # Escape LIKE wildcards; each term is always an ordinary literal.
            sql += " AND (" + " OR ".join(
                "content LIKE ? ESCAPE '\\'" for _ in terms
            ) + ")"
            for term in terms:
                escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                parameters.append(f"%{escaped}%")
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        # Always retrieve at most max_candidates; a large public limit must
        # never bypass the bounded candidate pool used for lexical ranking.
        parameters.append(self.max_candidates)
        async with aiosqlite.connect(self.path) as db:
            async with db.execute(sql, parameters) as cursor:
                rows = await cursor.fetchall()
        candidates = [Memory.model_validate_json(row[0]) for row in rows]
        return rank_memories(
            query, candidates, min(limit, self.max_candidates), self.ranker
        )

    async def delete(self, memory_id: str, *, scope: str) -> bool:
        if not scope.strip():
            raise ValueError("Memory scope must not be empty.")
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            cursor = await db.execute(
                "DELETE FROM memories WHERE id = ? AND scope = ?",
                (memory_id, scope),
            )
            await db.commit()
            return cursor.rowcount > 0
