"""Opt-in run-local resource governance."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from elynt.core.exceptions import RuntimeLimitError
from elynt.core.models import ModelRequest, RunMetrics, Usage
from elynt.observability.metrics import RunMeter
from elynt.runtime.context import TokenEstimator


@dataclass(frozen=True, slots=True)
class ExecutionBudget:
    max_total_tokens: int | None = None
    max_cost_usd: Decimal | None = None
    max_model_calls: int | None = None
    max_tool_calls: int | None = None

    def __post_init__(self) -> None:
        for value in (self.max_total_tokens, self.max_model_calls, self.max_tool_calls):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Budget counts must be positive integers.")
        if self.max_cost_usd is not None:
            cost = Decimal(str(self.max_cost_usd))
            if not cost.is_finite() or cost <= 0:
                raise ValueError("Cost budget must be finite and positive.")
            object.__setattr__(self, "max_cost_usd", cost)

    def restrict(self, other: ExecutionBudget | None) -> ExecutionBudget:
        """Overrides may tighten but never loosen defaults."""
        if other is None:
            return self
        return ExecutionBudget(
            max_total_tokens=other.max_total_tokens if self.max_total_tokens is None else (
                min(self.max_total_tokens, other.max_total_tokens)
                if other.max_total_tokens is not None else self.max_total_tokens
            ),
            max_model_calls=other.max_model_calls if self.max_model_calls is None else (
                min(self.max_model_calls, other.max_model_calls)
                if other.max_model_calls is not None else self.max_model_calls
            ),
            max_tool_calls=other.max_tool_calls if self.max_tool_calls is None else (
                min(self.max_tool_calls, other.max_tool_calls)
                if other.max_tool_calls is not None else self.max_tool_calls
            ),
            max_cost_usd=other.max_cost_usd if self.max_cost_usd is None else (
                min(self.max_cost_usd, other.max_cost_usd)
                if other.max_cost_usd is not None else self.max_cost_usd
            ),
        )


@dataclass(frozen=True, slots=True)
class BudgetProgress:
    """Explicit incomplete-run information; not a verified final output."""

    run_id: str
    session_id: str
    metrics: RunMetrics
    reason: str = "budget_exhausted"


class BudgetExceededError(RuntimeLimitError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        self.progress: BudgetProgress | None = None
        super().__init__(f"Execution budget stopped the run ({reason}).")


class BudgetController:
    def __init__(
        self, budget: ExecutionBudget, meter: RunMeter, estimator: TokenEstimator
    ) -> None:
        self.budget = budget
        self.meter = meter
        self.estimator = estimator

    def check(self, *, before_attempt: bool = False, reserve_calls: int = 0) -> None:
        b, m = self.budget, self.meter.snapshot()
        if b.max_model_calls is not None and before_attempt:
            if m.model_attempts + m.summary_calls + reserve_calls >= b.max_model_calls:
                raise BudgetExceededError("model_calls")
        if b.max_total_tokens is not None:
            if not m.usage_complete:
                raise BudgetExceededError("unknown_usage")
            if m.model_usage.total_tokens + m.summary_usage.total_tokens > b.max_total_tokens:
                raise BudgetExceededError("tokens")
        if b.max_cost_usd is not None:
            if m.total_cost_usd is None:
                raise BudgetExceededError("unknown_cost")
            if m.total_cost_usd > b.max_cost_usd:
                raise BudgetExceededError("cost")

    def prepare(
        self, request: ModelRequest, model: str | None, *, reserve_calls: int = 0
    ) -> ModelRequest:
        self.check(before_attempt=True, reserve_calls=reserve_calls)
        b, m = self.budget, self.meter.snapshot()
        if b.max_total_tokens is None and b.max_cost_usd is None:
            return request
        prompt = self.estimator.estimate(request.messages, request.tools)
        output = request.max_tokens
        if b.max_total_tokens is not None:
            remaining = (
                b.max_total_tokens - m.model_usage.total_tokens - m.summary_usage.total_tokens
            )
            available = remaining - prompt
            if available < 1:
                raise BudgetExceededError("tokens")
            output = min(output, available) if output is not None else available
        if b.max_cost_usd is not None:
            if output is None:
                raise BudgetExceededError("cost_requires_output_limit")
            estimate = self.meter.price(
                model, Usage(prompt_tokens=prompt, completion_tokens=output,
                             total_tokens=prompt + output)
            )
            if estimate is None or m.total_cost_usd is None:
                raise BudgetExceededError("unknown_cost")
            if m.total_cost_usd + estimate > b.max_cost_usd:
                raise BudgetExceededError("cost")
        return request.model_copy(update={"max_tokens": output})

    def prepare_summary(self, request: ModelRequest, model: str | None) -> ModelRequest | None:
        """Skip optional compaction if it would exhaust the known run budget."""
        try:
            return self.prepare(request, model, reserve_calls=1)
        except BudgetExceededError:
            return None
