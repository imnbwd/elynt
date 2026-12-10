from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Sequence
from copy import deepcopy
from typing import Any, cast

from elynt.core.models import RunContext, ToolCall, ToolResult
from elynt.policies.base import ExecutionPolicy, PolicyDecision
from elynt.tools.base import (
    ToolArgumentValidationError,
    ToolExecutionContext,
    ToolOutput,
    stringify_tool_output,
)
from elynt.tools.middleware import ToolMiddleware
from elynt.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_TRUNCATION_MARKER = "\n...[tool output truncated]"


class ToolDispatcher:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: ExecutionPolicy,
        timeout: float = 30.0,
        max_output_chars: int = 12_000,
        *,
        middlewares: Sequence[ToolMiddleware] = (),
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive.")
        if max_output_chars < 64:
            raise ValueError("max_output_chars must be at least 64.")
        self.registry = registry
        self.policy = policy
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.middlewares = tuple(middlewares)

    def _result(
        self,
        call: ToolCall,
        content: str,
        *,
        is_error: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> ToolResult:
        details: dict[str, Any] = dict(metadata or {})
        if len(content) > self.max_output_chars:
            details["truncated"] = True
            details["original_length"] = len(content)
            content = (
                content[: self.max_output_chars - len(_TRUNCATION_MARKER)]
                + _TRUNCATION_MARKER
            )
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            content=content,
            is_error=is_error,
            metadata=details,
        )

    async def execute(
        self,
        call: ToolCall,
        context: RunContext,
        *,
        invocation_id: str | None = None,
    ) -> ToolResult:
        """Execute a tool with an optional stable, run-local invocation identity."""
        dispatch_started = False
        try:
            decision = PolicyDecision(await self.policy.authorize(call, context))
            if decision is not PolicyDecision.ALLOW:
                reason = (
                    "Tool execution denied by policy."
                    if decision is PolicyDecision.DENY
                    else (
                        "Tool execution requires human approval; "
                        "no approval handler is configured."
                    )
                )
                return self._result(
                    call,
                    reason,
                    is_error=True,
                    metadata={"policy_decision": decision.value},
                )

            target = self.registry.get(call.name)
            # Provider call IDs are not necessarily unique across model turns.
            # The runtime supplies a stable step/index identity for each invocation.
            # Direct dispatcher callers may supply their own stable invocation_id.
            key_material = (
                f"{context.run_id}\0{context.session_id}\0{call.name}\0{call.id}"
                f"\0{invocation_id if invocation_id is not None else 'direct'}"
            )
            execution_context = ToolExecutionContext(
                run_id=context.run_id,
                session_id=context.session_id,
                tool_call_id=call.id,
                idempotency_key=hashlib.sha256(key_material.encode("utf-8")).hexdigest(),
            )
            async def invoke_at(index: int, arguments: dict[str, Any]) -> Any:
                if index < len(self.middlewares):
                    # Isolation: middleware cannot mutate the historical call
                    # and is only allowed to supply arguments for this tool.
                    candidate = call.model_copy(deep=True)
                    candidate.arguments = deepcopy(arguments)
                    middleware = self.middlewares[index]
                    next_called = False

                    async def call_next(updated: dict[str, Any]) -> Any:
                        nonlocal next_called
                        if next_called:
                            raise RuntimeError(
                                "Tool middleware must not invoke call_next more than once."
                            )
                        next_called = True
                        if not isinstance(updated, dict):
                            raise TypeError("Middleware next arguments must be a dictionary.")
                        return await invoke_at(index + 1, deepcopy(updated))

                    return await middleware(candidate, execution_context, call_next)
                if arguments != call.arguments:
                    # Middleware can change the effective arguments. Re-authorize
                    # that exact call before handing it to the actual tool.
                    effective = call.model_copy(
                        deep=True, update={"arguments": deepcopy(arguments)}
                    )
                    effective_decision = PolicyDecision(
                        await self.policy.authorize(effective, context)
                    )
                    if effective_decision is not PolicyDecision.ALLOW:
                        return ToolOutput(
                            "Modified tool arguments were not authorized.", is_error=True,
                            metadata={"policy_decision": effective_decision.value},
                        )
                invoke_with_context = getattr(target, "invoke_with_context", None)
                invocation: Awaitable[Any] = (
                    cast(
                        Awaitable[Any],
                        invoke_with_context(deepcopy(arguments), execution_context),
                    )
                    if callable(invoke_with_context)
                    else target.invoke(deepcopy(arguments))
                )
                return await invocation

            # Middleware and tools can have external effects from this point.
            dispatch_started = True
            value = await asyncio.wait_for(
                invoke_at(0, call.arguments), timeout=self.timeout
            )
            if isinstance(value, ToolOutput):
                return self._result(
                    call,
                    value.content,
                    is_error=value.is_error,
                    metadata=value.metadata,
                )
            return self._result(call, stringify_tool_output(value))
        except TimeoutError:
            return self._result(
                call,
                (
                    "Tool timed out: outcome unknown. Do not retry; verify effects."
                ),
                is_error=True,
                metadata={
                    "error_type": "timeout",
                    "execution_state": "unknown",
                    "retryable": False,
                },
            )
        except ToolArgumentValidationError:
            return self._result(
                call,
                (
                    f"Invalid arguments for tool '{call.name}'. "
                    "Check the tool schema and retry with valid values."
                ),
                is_error=True,
                metadata={"error_type": "invalid_arguments"},
            )
        except Exception as exc:
            # Never expose raw exception details. Once dispatch begins, an
            # exception cannot prove whether an external side effect completed.
            logger.error("Tool '%s' failed with %s.", call.name, type(exc).__name__)
            details: dict[str, Any] = {"error_type": type(exc).__name__}
            if dispatch_started:
                details.update({"execution_state": "unknown", "retryable": False})
                message = (
                    f"Tool '{call.name}' failed with an internal error; outcome unknown. "
                    "Do not retry automatically; verify external effects."
                )
            else:
                details["execution_state"] = "not_started"
                message = (
                    f"Tool '{call.name}' failed with an internal error. "
                    "Consult application diagnostics for details."
                )
            return self._result(call, message, is_error=True, metadata=details)
