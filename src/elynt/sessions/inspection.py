"""Read-only, scope-checked diagnostics over existing run records."""
from __future__ import annotations

from elynt.core.exceptions import RunNotFoundError, SessionNotFoundError, SessionScopeError
from elynt.core.models import RunInspection, RunRecord
from elynt.sessions.base import RunInspectionStore, SessionStore

_MAX_PAGE = 500


class RunInspector:
    def __init__(self, store: SessionStore) -> None:
        self.store = store

    def _reader(self) -> RunInspectionStore:
        if not isinstance(self.store, RunInspectionStore):
            raise NotImplementedError("This SessionStore does not support run inspection.")
        return self.store

    @staticmethod
    def _validate_page(offset: int, limit: int) -> None:
        if offset < 0 or not 1 <= limit <= _MAX_PAGE:
            raise ValueError("Offset must be nonnegative and limit must be 1..500.")

    async def _authorize(
        self, session_id: str, owner_scope: str | None, memory_scope: str | None
    ) -> None:
        session = await self.store.get_session(session_id)
        if session is None:
            raise SessionNotFoundError("Session does not exist.")
        if session.owner_scope != owner_scope or session.memory_scope != memory_scope:
            raise SessionScopeError("Session scopes do not match.")

    async def inspect(
        self,
        run_id: str,
        *,
        owner_scope: str | None = None,
        memory_scope: str | None = None,
        offset: int = 0,
        limit: int = 100,
        include_output: bool = False,
    ) -> RunInspection:
        self._validate_page(offset, limit)
        reader = self._reader()
        record = await reader.get_run(run_id)
        if record is None:
            raise RunNotFoundError("Run does not exist.")
        await self._authorize(record.session_id, owner_scope, memory_scope)
        events = await reader.read_run_events(run_id, offset=offset, limit=limit + 1)
        has_more = len(events) > limit
        events = events[:limit]
        if not include_output:
            for index, event in enumerate(events):
                # Do not include the final assistant answer by default. Keep
                # terminal metrics without introducing another storage pipeline.
                if event.result is not None:
                    data = dict(event.data)
                    data["metrics"] = event.result.metrics.model_dump(mode="json")
                    events[index] = event.model_copy(
                        deep=True, update={"data": data, "result": None}
                    )
        return RunInspection(
            run=record,
            events=events,
            next_offset=offset + limit if has_more else None,
        )

    async def list_runs(
        self,
        session_id: str,
        *,
        owner_scope: str | None = None,
        memory_scope: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> list[RunRecord]:
        self._validate_page(offset, limit)
        reader = self._reader()
        await self._authorize(session_id, owner_scope, memory_scope)
        return await reader.list_runs(session_id, offset=offset, limit=limit)
