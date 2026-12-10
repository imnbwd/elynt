from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    import aiosqlite
except ModuleNotFoundError as exc:
    if exc.name != "aiosqlite":
        raise
    raise ImportError(
        "SQLite storage requires the optional 'sqlite' dependency. "
        'Install with: pip install "elynt[sqlite]"'
    ) from exc

from elynt.core.exceptions import SessionBusyError
from elynt.core.models import Message, RunEvent, RunRecord, Session


class SQLiteSessionStore:
    """SQLite persistence for sessions, messages, runs, and run events."""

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
                await db.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        payload TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        payload TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
                    CREATE TABLE IF NOT EXISTS runs (
                        id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        error TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_runs_session_status
                    ON runs(session_id, status);
                    CREATE TABLE IF NOT EXISTS run_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        payload TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_run_events_run ON run_events(run_id, id);
                    """
                )
                await db.commit()
            self._initialized = True

    async def create_session(
        self,
        agent_name: str,
        metadata: dict[str, Any] | None = None,
        session_id: str | None = None,
        *,
        owner_scope: str | None = None,
        memory_scope: str | None = None,
    ) -> Session:
        if owner_scope is not None and not owner_scope.strip():
            raise ValueError("owner_scope must not be blank.")
        if memory_scope is not None and not memory_scope.strip():
            raise ValueError("memory_scope must not be blank.")
        await self.initialize()
        session = Session(
            id=session_id or str(uuid4()),
            agent_name=agent_name,
            owner_scope=owner_scope,
            memory_scope=memory_scope,
            metadata=metadata or {},
        )
        async with aiosqlite.connect(self.path) as db:
            try:
                await db.execute(
                    "INSERT INTO sessions(id, payload) VALUES (?, ?)",
                    (session.id, session.model_dump_json()),
                )
                await db.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError("Session already exists.") from exc
        return session

    async def get_session(self, session_id: str) -> Session | None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            async with db.execute(
                "SELECT payload FROM sessions WHERE id = ?", (session_id,)
            ) as cursor:
                row = await cursor.fetchone()
        return Session.model_validate_json(row[0]) if row else None

    async def list_messages(self, session_id: str, limit: int | None = None) -> list[Message]:
        await self.initialize()
        if limit is None:
            query = "SELECT payload FROM messages WHERE session_id = ? ORDER BY id"
            parameters: tuple[Any, ...] = (session_id,)
        else:
            query = (
                "SELECT payload FROM messages WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?"
            )
            parameters = (session_id, max(0, limit))
        async with aiosqlite.connect(self.path) as db:
            async with db.execute(query, parameters) as cursor:
                rows = list(await cursor.fetchall())
        if limit is not None:
            rows.reverse()
        return [Message.model_validate_json(row[0]) for row in rows]

    async def append_message(self, session_id: str, message: Message) -> None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            async with db.execute(
                "SELECT payload FROM sessions WHERE id = ?", (session_id,)
            ) as cursor:
                row = await cursor.fetchone()
            if row is None:
                raise KeyError(f"Session '{session_id}' does not exist.")
            await db.execute(
                "INSERT INTO messages(session_id, payload) VALUES (?, ?)",
                (session_id, message.model_dump_json()),
            )
            session = Session.model_validate_json(row[0])
            session.updated_at = datetime.now(UTC)
            await db.execute(
                "UPDATE sessions SET payload = ? WHERE id = ?",
                (session.model_dump_json(), session_id),
            )
            await db.commit()

    async def start_run(self, session_id: str, run_id: str) -> None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            # Serialize the check and insert across connections/processes.
            await db.execute("BEGIN IMMEDIATE")
            async with db.execute(
                "SELECT 1 FROM runs WHERE session_id = ? AND status = 'running' LIMIT 1",
                (session_id,),
            ) as cursor:
                if await cursor.fetchone() is not None:
                    raise SessionBusyError("Session has an active or unrecovered run.")
            try:
                await db.execute(
                    "INSERT INTO runs(id, session_id, status, started_at) VALUES (?, ?, ?, ?)",
                    (run_id, session_id, "running", datetime.now(UTC).isoformat()),
                )
                await db.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError("Run identifier already exists.") from exc

    async def finish_run(
        self,
        run_id: str,
        status: str,
        error: str | None = None,
    ) -> None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            await db.execute(
                "UPDATE runs SET status = ?, finished_at = ?, error = ? "
                "WHERE id = ? AND status = 'running'",
                (status, datetime.now(UTC).isoformat(), error, run_id),
            )
            await db.commit()

    async def fail_running_runs(self, session_id: str) -> int:
        """Seal stale running records only during explicit, exclusive recovery."""
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            cursor = await db.execute(
                "UPDATE runs SET status = 'failed', finished_at = ?, error = ? "
                "WHERE session_id = ? AND status = 'running'",
                (datetime.now(UTC).isoformat(), "Recovered after interruption.", session_id),
            )
            await db.commit()
            return cursor.rowcount

    async def append_event(self, event: RunEvent) -> None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            await db.execute(
                "INSERT INTO run_events(run_id, payload) VALUES (?, ?)",
                (event.run_id, event.model_dump_json()),
            )
            await db.commit()

    async def get_run(self, run_id: str) -> RunRecord | None:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT id AS run_id, session_id, status, started_at, finished_at, error "
                "FROM runs WHERE id = ?", (run_id,),
            ) as cursor:
                row = await cursor.fetchone()
        return RunRecord.model_validate(dict(row)) if row is not None else None

    async def list_runs(
        self, session_id: str, *, offset: int, limit: int
    ) -> list[RunRecord]:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT id AS run_id, session_id, status, started_at, finished_at, error "
                "FROM runs WHERE session_id = ? ORDER BY started_at DESC, id DESC "
                "LIMIT ? OFFSET ?", (session_id, limit, offset),
            ) as cursor:
                rows = await cursor.fetchall()
        return [RunRecord.model_validate(dict(row)) for row in rows]

    async def read_run_events(
        self, run_id: str, *, offset: int, limit: int
    ) -> list[RunEvent]:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            async with db.execute(
                "SELECT payload FROM run_events WHERE run_id = ? ORDER BY id LIMIT ? OFFSET ?",
                (run_id, limit, offset),
            ) as cursor:
                rows = await cursor.fetchall()
        return [RunEvent.model_validate_json(row[0]) for row in rows]

    async def list_events(self, run_id: str) -> list[RunEvent]:
        await self.initialize()
        async with aiosqlite.connect(self.path) as db:
            async with db.execute(
                "SELECT payload FROM run_events WHERE run_id = ? ORDER BY id", (run_id,)
            ) as cursor:
                rows = list(await cursor.fetchall())
        return [RunEvent.model_validate_json(row[0]) for row in rows]
