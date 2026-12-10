from __future__ import annotations

from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from elynt.core.exceptions import SessionBusyError
from elynt.core.models import Message, RunEvent, RunRecord, Session, utc_now


class SessionStore(Protocol):
    async def create_session(
        self,
        agent_name: str,
        metadata: dict[str, Any] | None = None,
        session_id: str | None = None,
        *,
        owner_scope: str | None = None,
        memory_scope: str | None = None,
    ) -> Session: ...

    async def get_session(self, session_id: str) -> Session | None: ...

    async def list_messages(self, session_id: str, limit: int | None = None) -> list[Message]: ...

    async def append_message(self, session_id: str, message: Message) -> None: ...

    async def start_run(self, session_id: str, run_id: str) -> None: ...
    # Shared-store adapters must atomically reject another running session record.

    async def finish_run(
        self,
        run_id: str,
        status: str,
        error: str | None = None,
    ) -> None: ...

    async def append_event(self, event: RunEvent) -> None: ...


@runtime_checkable
class AbandonedRunRecovery(Protocol):
    """Optional storage contract for explicit, externally synchronized recovery."""

    async def fail_running_runs(self, session_id: str) -> int: ...


@runtime_checkable
class RunInspectionStore(Protocol):
    """Optional read-side contract; legacy custom stores need not implement it."""

    async def get_run(self, run_id: str) -> RunRecord | None: ...

    async def list_runs(
        self, session_id: str, *, offset: int, limit: int
    ) -> list[RunRecord]: ...

    async def read_run_events(
        self, run_id: str, *, offset: int, limit: int
    ) -> list[RunEvent]: ...


class InMemorySessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._messages: dict[str, list[Message]] = {}
        self._runs: dict[str, dict[str, str | None]] = {}
        self._events: dict[str, list[RunEvent]] = {}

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
        session = Session(
            id=session_id or str(uuid4()),
            agent_name=agent_name,
            owner_scope=owner_scope,
            memory_scope=memory_scope,
            metadata=metadata or {},
        )
        if session.id in self._sessions:
            raise ValueError("Session already exists.")
        self._sessions[session.id] = session.model_copy(deep=True)
        self._messages[session.id] = []
        return session.model_copy(deep=True)

    async def get_session(self, session_id: str) -> Session | None:
        session = self._sessions.get(session_id)
        return session.model_copy(deep=True) if session is not None else None

    async def list_messages(self, session_id: str, limit: int | None = None) -> list[Message]:
        if limit is not None and limit <= 0:
            return []
        messages = self._messages.get(session_id, [])
        selected = messages[-limit:] if limit is not None else messages
        return [message.model_copy(deep=True) for message in selected]

    async def append_message(self, session_id: str, message: Message) -> None:
        if session_id not in self._sessions:
            raise KeyError(f"Session '{session_id}' does not exist.")
        self._messages[session_id].append(message.model_copy(deep=True))

    async def start_run(self, session_id: str, run_id: str) -> None:
        if run_id in self._runs:
            raise ValueError("Run identifier already exists.")
        if any(
            run["session_id"] == session_id and run["status"] == "running"
            for run in self._runs.values()
        ):
            raise SessionBusyError("Session has an active or unrecovered run.")
        self._runs[run_id] = {
            "session_id": session_id,
            "status": "running",
            "error": None,
            "started_at": utc_now().isoformat(),
            "finished_at": None,
        }

    async def finish_run(
        self,
        run_id: str,
        status: str,
        error: str | None = None,
    ) -> None:
        run = self._runs.get(run_id)
        if run is not None and run["status"] == "running":
            run.update({"status": status, "error": error,
                        "finished_at": utc_now().isoformat()})

    async def fail_running_runs(self, session_id: str) -> int:
        count = 0
        for run in self._runs.values():
            if run["session_id"] == session_id and run["status"] == "running":
                run.update({"status": "failed", "error": "Recovered after interruption.",
                            "finished_at": utc_now().isoformat()})
                count += 1
        return count

    async def append_event(self, event: RunEvent) -> None:
        self._events.setdefault(event.run_id, []).append(event.model_copy(deep=True))

    async def get_run(self, run_id: str) -> RunRecord | None:
        record = self._runs.get(run_id)
        return RunRecord.model_validate({"run_id": run_id, **record}) if record else None

    async def list_runs(
        self, session_id: str, *, offset: int, limit: int
    ) -> list[RunRecord]:
        records = [
            RunRecord.model_validate({"run_id": key, **record})
            for key, record in self._runs.items() if record["session_id"] == session_id
        ]
        records.sort(key=lambda item: (item.started_at, item.run_id), reverse=True)
        return records[offset:offset + limit]

    async def read_run_events(
        self, run_id: str, *, offset: int, limit: int
    ) -> list[RunEvent]:
        return [
            event.model_copy(deep=True)
            for event in self._events.get(run_id, [])[offset:offset + limit]
        ]

    async def list_events(self, run_id: str) -> list[RunEvent]:
        return [
            event.model_copy(deep=True)
            for event in self._events.get(run_id, [])
        ]
