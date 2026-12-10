"""Minimal composable middleware for authorized tool invocations."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from elynt.core.models import ToolCall
from elynt.tools.base import ToolExecutionContext

# The target tool is fixed *after* authorization. Middleware can replace
# arguments but cannot reroute execution to another tool or bypass policy.
ToolNext = Callable[[dict[str, Any]], Awaitable[Any]]


class ToolMiddleware(Protocol):
    """Surround a tool invocation; first registered middleware is outermost."""

    async def __call__(
        self,
        call: ToolCall,
        context: ToolExecutionContext,
        call_next: ToolNext,
    ) -> Any: ...
