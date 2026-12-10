"""Optional SQLite adapter for persistent conversation summary checkpoints."""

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

from elynt.sessions.summary import SummaryCheckpoint


class SQLiteSummaryStore:
    def __init__(self, path: str | Path = "elynt.db") -> None:
        self.path = str(Path(path).expanduser().resolve())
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
                    CREATE TABLE IF NOT EXISTS context_summaries (
                        session_id TEXT PRIMARY KEY,
                        covered_messages INTEGER NOT NULL,
                        summary TEXT NOT NULL,
                        owner_scope TEXT
                    )
                    """
                )
                async with db.execute("PRAGMA table_info(context_summaries)") as cursor:
                    columns = {row[1] for row in await cursor.fetchall()}
                if "owner_scope" not in columns:
                    await db.execute(
                        "ALTER TABLE context_summaries ADD COLUMN owner_scope TEXT"
                    )
                await db.commit()
            self._initialized = True

    async def get(self, session_id: str) -> SummaryCheckpoint | None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            async with db.execute(
                "SELECT covered_messages, summary, owner_scope "
                "FROM context_summaries WHERE session_id = ?",
                (session_id,),
            ) as cursor:
                row = await cursor.fetchone()
        if row is None:
            return None
        return SummaryCheckpoint(
            session_id=session_id, covered_messages=row[0],
            summary=row[1], owner_scope=row[2]
        )

    async def save(self, checkpoint: SummaryCheckpoint) -> None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            cursor = await db.execute(
                """
                INSERT INTO context_summaries(
                    session_id, covered_messages, summary, owner_scope
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    covered_messages = excluded.covered_messages,
                    summary = excluded.summary
                WHERE excluded.covered_messages >= context_summaries.covered_messages
                  AND context_summaries.owner_scope IS excluded.owner_scope
                """,
                (
                    checkpoint.session_id,
                    checkpoint.covered_messages,
                    checkpoint.summary,
                    checkpoint.owner_scope,
                ),
            )
            if cursor.rowcount == 0:
                async with db.execute(
                    "SELECT owner_scope FROM context_summaries WHERE session_id = ?",
                    (checkpoint.session_id,),
                ) as existing:
                    row = await existing.fetchone()
                if row is not None and row[0] != checkpoint.owner_scope:
                    raise ValueError("Cannot change owner of an existing summary.")
            await db.commit()
