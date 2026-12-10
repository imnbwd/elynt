"""Optional explicit USD cost estimates; never guess provider pricing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from elynt.core.models import Usage

_MILLION = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class TokenPrices:
    """USD per million input/output tokens; caller supplies current rates."""

    input_per_million: Decimal
    output_per_million: Decimal

    def __post_init__(self) -> None:
        for value in (self.input_per_million, self.output_per_million):
            if not value.is_finite() or value < 0:
                raise ValueError("Token prices must be finite and non-negative.")


class CostCalculator(Protocol):
    def estimate_usd(self, model: str | None, usage: Usage) -> Decimal | None: ...


class StaticCostCalculator:
    """Model-rate lookup. Unknown models return None, not a misleading zero."""

    def __init__(self, prices: Mapping[str, TokenPrices]) -> None:
        self._prices = dict(prices)

    def estimate_usd(self, model: str | None, usage: Usage) -> Decimal | None:
        rates = self._prices.get(model) if model else None
        if rates is None:
            return None
        return (
            rates.input_per_million * Decimal(usage.prompt_tokens)
            + rates.output_per_million * Decimal(usage.completion_tokens)
        ) / _MILLION
