from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, cast, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from elynt.core.models import ToolDefinition


class ToolArgumentValidationError(ValueError):
    """Tool arguments did not match the generated schema."""


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """Optional structured outcome for adapters and middleware."""

    content: str
    is_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Trusted execution metadata injected into context-aware tools."""

    run_id: str
    session_id: str
    tool_call_id: str
    idempotency_key: str


class Tool(Protocol):
    @property
    def definition(self) -> ToolDefinition: ...

    async def invoke(self, arguments: dict[str, Any]) -> Any: ...


class ContextAwareTool(Protocol):
    """Optional extension for tools that need trusted runtime execution context."""

    async def invoke_with_context(
        self,
        arguments: dict[str, Any],
        context: ToolExecutionContext,
    ) -> Any: ...


class FunctionTool:
    """Wrap a Python callable as a schema-validated async tool."""

    def __init__(
        self,
        function: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        self.function = function
        self.name = name or function.__name__
        self.description = (description or inspect.getdoc(function) or self.name).strip()
        signature = inspect.signature(function)
        try:
            type_hints = get_type_hints(function)
        except (NameError, TypeError):
            type_hints = {}

        fields: dict[str, tuple[Any, Any]] = {}
        self._context_parameter: str | None = None
        for parameter in signature.parameters.values():
            annotation = type_hints.get(
                parameter.name,
                parameter.annotation
                if parameter.annotation is not inspect.Parameter.empty
                else Any,
            )
            if annotation is ToolExecutionContext:
                if parameter.kind is not inspect.Parameter.KEYWORD_ONLY:
                    raise TypeError(
                        "ToolExecutionContext must be declared as a keyword-only parameter."
                    )
                if self._context_parameter is not None:
                    raise TypeError("A tool may declare only one ToolExecutionContext parameter.")
                self._context_parameter = parameter.name
                continue

            if parameter.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                raise TypeError(
                    f"Tool parameter '{parameter.name}' must be keyword-compatible."
                )
            default = (
                parameter.default
                if parameter.default is not inspect.Parameter.empty
                else ...
            )
            fields[parameter.name] = (annotation, default)

        model_name = "".join(part.title() for part in self.name.replace("-", "_").split("_"))
        # Dynamic fields are valid at runtime; the static overload cannot express them.
        model_factory = cast(Callable[..., type[BaseModel]], create_model)
        self._arguments_model = model_factory(
            f"{model_name or 'Tool'}Arguments",
            __config__=ConfigDict(extra="forbid"),
            **fields,
        )
        self._definition = ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self._arguments_model.model_json_schema(),
        )

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def invoke(self, arguments: dict[str, Any]) -> Any:
        return await self._invoke(arguments, context=None)

    async def invoke_with_context(
        self,
        arguments: dict[str, Any],
        context: ToolExecutionContext,
    ) -> Any:
        return await self._invoke(arguments, context=context)

    async def _invoke(
        self,
        arguments: dict[str, Any],
        *,
        context: ToolExecutionContext | None,
    ) -> Any:
        try:
            parsed = self._arguments_model.model_validate(arguments)
        except ValidationError as exc:
            raise ToolArgumentValidationError(
                f"Invalid arguments for tool '{self.name}'."
            ) from exc

        # Preserve validated Python objects such as BaseModel, Enum, and datetime.
        kwargs = {name: getattr(parsed, name) for name in type(parsed).model_fields}
        if self._context_parameter is not None:
            if context is None:
                raise RuntimeError(
                    "This tool requires runtime execution context and must be invoked by Elynt."
                )
            kwargs[self._context_parameter] = context
        if inspect.iscoroutinefunction(self.function):
            return await self.function(**kwargs)
        result = await asyncio.to_thread(self.function, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result


@overload
def tool(
    function: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
) -> FunctionTool: ...


@overload
def tool(
    function: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(
    function: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> FunctionTool | Callable[[Callable[..., Any]], FunctionTool]:
    """Decorator that turns a callable into a registered-tool candidate."""

    def decorate(target: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(target, name=name, description=description)

    if function is not None:
        return decorate(function)
    return decorate


def stringify_tool_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)
