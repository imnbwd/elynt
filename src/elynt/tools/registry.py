from collections.abc import Callable, Iterable
from typing import Any, cast

from elynt.core.exceptions import ToolNotFoundError
from elynt.core.models import ToolDefinition
from elynt.tools.base import FunctionTool, Tool


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool | Callable[..., Any]] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for candidate in tools:
            self.add(candidate)

    def add(self, candidate: Tool | Callable[..., Any]) -> None:
        if isinstance(candidate, FunctionTool):
            resolved: Tool = candidate
        elif hasattr(candidate, "definition") and hasattr(candidate, "invoke"):
            resolved = cast(Tool, candidate)
        elif callable(candidate):
            resolved = FunctionTool(candidate)
        else:
            raise TypeError("Tool must implement definition and invoke, or be callable.")

        name = resolved.definition.name
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = resolved

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.") from exc

    @property
    def definitions(self) -> list[ToolDefinition]:
        return [item.definition for item in self._tools.values()]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)
