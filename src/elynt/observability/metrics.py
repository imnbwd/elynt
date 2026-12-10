"""Small per-run aggregate; usage and prices are reported separately."""

from __future__ import annotations

import logging
from decimal import Decimal
from time import perf_counter

from elynt.core.models import RunMetrics, Usage
from elynt.observability.pricing import CostCalculator

logger = logging.getLogger(__name__)


class RunMeter:
    """Run-local accounting; no global state, prompt capture, or telemetry dependency."""

    def __init__(self, pricing: CostCalculator | None) -> None:
        self.metrics = RunMetrics()
        self.pricing = pricing
        self._started = perf_counter()
        self._model_cost = Decimal(0)
        self._summary_cost = Decimal(0)
        self._model_cost_complete = pricing is not None
        self._summary_cost_complete = pricing is not None

    def price(self, model: str | None, usage: Usage | None) -> Decimal | None:
        if usage is None or self.pricing is None:
            return None
        try:
            return self.pricing.estimate_usd(model, usage)
        except Exception:
            # Pricing is optional observability and must never fail an Agent run.
            logger.warning("Cost estimation failed; reporting the cost as unknown.")
            return None

    def model_attempt(self) -> None:
        self.metrics.model_attempts += 1

    def model_retry(self) -> None:
        self.metrics.model_retries += 1

    def model_failure(self) -> None:
        # Failed attempts may still have consumed billable tokens.
        self.metrics.usage_complete = False
        self._model_cost_complete = False

    def model_response(
        self, model: str | None, usage: Usage | None
    ) -> Decimal | None:
        self.metrics.model_calls += 1
        if usage is None:
            self.metrics.usage_complete = False
            self._model_cost_complete = False
            return None
        self.metrics.model_usage = self.metrics.model_usage + usage
        amount = self.price(model, usage)
        if amount is None:
            self._model_cost_complete = False
        else:
            self._model_cost += amount
        return amount

    def summary_call(
        self, model: str | None, usage: Usage | None, *, success: bool
    ) -> Decimal | None:
        self.metrics.summary_calls += 1
        if not success:
            self.metrics.summary_failures += 1
        if usage is None:
            self.metrics.usage_complete = False
            self._summary_cost_complete = False
            return None
        self.metrics.summary_usage = self.metrics.summary_usage + usage
        amount = self.price(model, usage)
        if amount is None:
            self._summary_cost_complete = False
        else:
            self._summary_cost += amount
        return amount

    def tool_result(self, *, is_error: bool) -> None:
        self.metrics.tool_calls += 1
        if is_error:
            self.metrics.tool_errors += 1

    def snapshot(self) -> RunMetrics:
        result = self.metrics.model_copy(deep=True)
        result.duration_ms = round((perf_counter() - self._started) * 1000, 3)
        if self._model_cost_complete:
            result.model_cost_usd = self._model_cost
        if self._summary_cost_complete:
            result.summary_cost_usd = self._summary_cost
        if result.model_cost_usd is not None and result.summary_cost_usd is not None:
            result.total_cost_usd = result.model_cost_usd + result.summary_cost_usd
        return result
