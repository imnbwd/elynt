from __future__ import annotations

import inspect
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable

from elynt.core.models import RunEvent

logger = logging.getLogger(__name__)
EventHandler = Callable[[RunEvent], object | Awaitable[object]]


async def _invoke(handler: EventHandler, event: RunEvent) -> None:
    result = handler(event)
    if inspect.isawaitable(result):
        await result


class EventBus:
    """Broadcasts lifecycle events to observability subscribers."""

    def __init__(self) -> None:
        self._handlers: list[EventHandler] = []

    def subscribe(self, handler: EventHandler) -> None:
        self._handlers.append(handler)

    def unsubscribe(self, handler: EventHandler) -> None:
        if handler in self._handlers:
            self._handlers.remove(handler)

    async def publish(self, event: RunEvent) -> None:
        for handler in tuple(self._handlers):
            try:
                await _invoke(handler, event.model_copy(deep=True))
            except Exception:
                logger.exception("Elynt event subscriber failed for %s", event.type)


class HookRegistry:
    """Registers observational lifecycle hooks by event type."""

    def __init__(self) -> None:
        self._hooks: dict[str, list[EventHandler]] = defaultdict(list)

    def register(self, event_type: str, handler: EventHandler) -> None:
        self._hooks[event_type].append(handler)

    async def dispatch(self, event: RunEvent) -> None:
        for handler in tuple(self._hooks.get(event.type, [])):
            try:
                await _invoke(handler, event.model_copy(deep=True))
            except Exception:
                logger.exception("Elynt hook failed for %s", event.type)
