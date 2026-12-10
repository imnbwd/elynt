"""Validation of persisted assistant/tool message ordering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from elynt.core.models import Message, ToolCall


@dataclass(frozen=True, slots=True)
class ToolHistoryState:
    outstanding: tuple[ToolCall, ...]
    is_valid: bool
    can_recover: bool


def inspect_tool_history(history: Sequence[Message]) -> ToolHistoryState:
    """Inspect tool-call pairing and determine whether tail recovery is safe."""
    outstanding: dict[str, ToolCall] = {}
    last_batch_ids: set[str] = set()
    malformed = False

    for message in history:
        if message.role == "assistant":
            if outstanding:
                malformed = True
            if not message.tool_calls:
                continue

            ids = [call.id for call in message.tool_calls]
            # A provider may reuse an ID in a later, completed batch.
            # Only IDs within the same batch must be unique.
            if len(ids) != len(set(ids)) or any(not call_id for call_id in ids):
                malformed = True
            last_batch_ids = set(ids)
            outstanding.update((call.id, call) for call in message.tool_calls)
        elif message.role == "tool":
            call_id = message.tool_call_id
            if call_id is None or call_id not in outstanding:
                malformed = True
            else:
                outstanding.pop(call_id)
        elif outstanding:
            malformed = True

    calls = tuple(outstanding.values())
    can_recover = (
        not malformed
        and bool(calls)
        and bool(last_batch_ids)
        and {call.id for call in calls}.issubset(last_batch_ids)
    )
    return ToolHistoryState(
        outstanding=calls,
        is_valid=not malformed,
        can_recover=can_recover,
    )
