"""Provider execution, retry policy, and model-call event production."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from elynt.core.exceptions import ProviderError, RetryableProviderError
from elynt.core.models import ModelRequest, ModelResponse, RunEvent
from elynt.models.base import ModelProvider
from elynt.observability.metrics import RunMeter
from elynt.runtime.budget import BudgetController

EventEmitter = Callable[[str, dict[str, Any]], Awaitable[RunEvent]]


@dataclass(frozen=True, slots=True)
class ModelExecutionResult:
    response: ModelResponse


class ModelExecutor:
    """Executes one model request without owning session or run persistence."""

    def __init__(
        self,
        provider: ModelProvider,
        meter: RunMeter,
        *,
        max_attempts: int,
        retry_initial_delay: float,
        retry_max_delay: float,
        budget: BudgetController | None = None,
    ) -> None:
        self.provider = provider
        self.meter = meter
        self.max_attempts = max_attempts
        self.retry_initial_delay = retry_initial_delay
        self.retry_max_delay = retry_max_delay
        self.budget = budget

    async def execute(
        self,
        request: ModelRequest,
        *,
        step: int,
        emit: EventEmitter,
        emit_text_deltas: bool = True,
    ) -> AsyncIterator[RunEvent | ModelExecutionResult]:
        response: ModelResponse | None = None
        streamed_text = False
        request_model = request.model or getattr(self.provider, "model", None)
        model_started = perf_counter()

        for attempt in range(1, self.max_attempts + 1):
            received_event = False
            attempt_started = perf_counter()
            if self.budget is not None:
                request = self.budget.prepare(request, request_model)
            self.meter.model_attempt()
            try:
                async for model_event in self.provider.stream(request):
                    received_event = True
                    if model_event.kind == "text_delta":
                        if response is not None:
                            raise ProviderError("Model emitted text after its final response.")
                        if model_event.delta:
                            streamed_text = True
                            if emit_text_deltas:
                                yield await emit(
                                    "text_delta",
                                    {"delta": model_event.delta, "step": step},
                                )
                    elif model_event.kind == "response":
                        if response is not None:
                            raise ProviderError("Model emitted more than one final response.")
                        candidate = model_event.response
                        if candidate is None or candidate.message.role != "assistant":
                            raise ProviderError(
                                "Model final response must contain an assistant message."
                            )
                        response = candidate
                break
            except RetryableProviderError:
                self.meter.model_failure()
                if received_event or attempt == self.max_attempts:
                    raise
                self.meter.model_retry()
                delay = min(
                    self.retry_initial_delay * (2 ** (attempt - 1)),
                    self.retry_max_delay,
                )
                yield await emit(
                    "model.retrying",
                    {
                        "step": step,
                        "next_attempt": attempt + 1,
                        "delay_seconds": delay,
                        "duration_ms": round(
                            (perf_counter() - attempt_started) * 1000, 3
                        ),
                        "model": request_model,
                    },
                )
                await asyncio.sleep(delay)
            except BaseException:
                self.meter.model_failure()
                raise

        if response is None:
            self.meter.model_failure()
            raise ProviderError("Model provider stream ended without a final response.")

        if response.message.content and not streamed_text and emit_text_deltas:
            yield await emit(
                "text_delta",
                {"delta": response.message.content, "step": step},
            )

        model_cost = self.meter.model_response(request_model, response.usage)
        yield await emit(
            "model.responded",
            {
                "step": step,
                "model": request_model,
                "duration_ms": round((perf_counter() - model_started) * 1000, 3),
                "finish_reason": response.finish_reason,
                "tool_calls": len(response.message.tool_calls),
                "usage": response.usage.model_dump() if response.usage else None,
                "cost_usd": str(model_cost) if model_cost is not None else None,
            },
        )
        yield ModelExecutionResult(response=response)
