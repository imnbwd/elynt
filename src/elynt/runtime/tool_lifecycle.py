"""Tool-call persistence, interruption, and recovery lifecycle."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from elynt.core.models import Message, RunEvent, ToolCall, ToolResult
from elynt.sessions.base import SessionStore

EventEmitter = Callable[[str, str, dict[str, Any]], Awaitable[RunEvent]]


class ToolLifecycle:
    """Owns tool-result persistence and interruption settlement for a run."""

    def __init__(self, session_store: SessionStore, emit: EventEmitter) -> None:
        self.session_store = session_store
        self.emit = emit

    async def append_result(
        self,
        session_id: str,
        context_messages: list[Message],
        call: ToolCall,
        result: ToolResult,
    ) -> None:
        message = Message(
            role="tool",
            name=call.name,
            tool_call_id=call.id,
            content=result.content,
        )
        await self.session_store.append_message(session_id, message)
        context_messages.append(message)

    @staticmethod
    def interrupted_result(
        call: ToolCall, *, started: bool, recovered: bool = False
    ) -> ToolResult:
        # A process crash cannot tell us whether an external side effect completed.
        message = (
            "Tool call outcome is unknown after interruption. "
            "Do not retry automatically; confirm external effects first."
            if started
            else "Tool call was not started because the run was interrupted."
        )
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            content=message,
            is_error=True,
            metadata={
                "error_type": "interrupted",
                "execution_state": "unknown" if started else "not_started",
                "recovered": recovered,
            },
        )

    async def settle_pending_tools(
        self,
        run_id: str,
        session_id: str,
        pending: dict[str, ToolCall],
        started_ids: set[str],
    ) -> None:
        # An append may have committed just before cancellation was delivered.
        # Avoid writing a second response for a tool whose result already exists.
        stored = await self.session_store.list_messages(session_id)
        current_ids = set(pending)
        last_assistant = next(
            (
                index
                for index in range(len(stored) - 1, -1, -1)
                if stored[index].role == "assistant"
                and any(call.id in current_ids for call in stored[index].tool_calls)
            ),
            -1,
        )
        if last_assistant < 0:
            # The append may have been cancelled before committing. Never
            # manufacture a tool result without its persisted assistant call.
            pending.clear()
            started_ids.difference_update(current_ids)
            return
        resolved_ids = {
            message.tool_call_id
            for message in stored[last_assistant + 1:]
            if message.role == "tool" and message.tool_call_id is not None
        }
        for call in tuple(pending.values()):
            started = call.id in started_ids
            if call.id in resolved_ids:
                pending.pop(call.id, None)
                started_ids.discard(call.id)
                continue
            result = self.interrupted_result(call, started=started)
            await self.append_result(session_id, [], call, result)
            pending.pop(call.id, None)
            started_ids.discard(call.id)
            await self.emit(
                run_id,
                "tool.interrupted",
                {
                    "name": call.name,
                    "tool_call_id": call.id,
                    "execution_state": "unknown" if started else "not_started",
                },
            )
