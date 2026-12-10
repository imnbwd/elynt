"""Optional category caps without changing persisted history or tool schemas."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from elynt.core.exceptions import ContextBudgetError
from elynt.core.models import Message, ToolDefinition

if TYPE_CHECKING:
    from elynt.runtime.context import TokenEstimator


@dataclass(frozen=True, slots=True)
class ContextLimits:
    """Estimated input-token caps; None means no additional category limit.

    Fixed instructions, tool definitions and the active turn are never
    silently truncated. Only optional historical turns and summaries may
    be dropped. Reference memory has its own existing retrieval budget.
    """

    system_tokens: int | None = None
    tool_schema_tokens: int | None = None
    history_tokens: int | None = None
    current_turn_tokens: int | None = None

    def __post_init__(self) -> None:
        for value in (
            self.system_tokens, self.tool_schema_tokens,
            self.history_tokens, self.current_turn_tokens,
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Context category limits must be positive integers.")

    def select(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        estimator: TokenEstimator,
        *,
        prefix_size: int,
        has_summary: bool,
    ) -> tuple[list[Message], int]:
        if not 1 <= prefix_size <= len(messages):
            raise ContextBudgetError("Invalid fixed context boundary.")
        prefix = messages[:prefix_size]
        history = messages[prefix_size + int(has_summary):]
        if not history or history[0].role != "user":
            raise ContextBudgetError("Context history must start with a user turn.")
        turns = [i for i, item in enumerate(history) if item.role == "user"]
        current_start = turns[-1]
        current = history[current_start:]
        self._require(
            estimator.estimate([m for m in prefix if m.role == "system"], []),
            self.system_tokens, "system instructions",
        )
        self._require(
            estimator.estimate([], tools), self.tool_schema_tokens, "tool schemas"
        )
        self._require(
            estimator.estimate(current, []), self.current_turn_tokens, "current turn"
        )

        summary = messages[prefix_size:prefix_size + int(has_summary)]
        prior = history[:current_start]
        removed = 0
        if self.history_tokens is not None:
            while estimator.estimate([*summary, *prior], []) > self.history_tokens:
                if summary:
                    # Summary is older than every remaining complete historical turn.
                    summary = []
                    removed += 1
                elif prior:
                    boundary = next(
                        (i for i, item in enumerate(prior) if i > 0 and item.role == "user"),
                        len(prior),
                    )
                    prior = prior[boundary:]
                    removed += boundary
                else:
                    break
        return [*prefix, *summary, *prior, *current], removed

    @staticmethod
    def _require(estimate: int, limit: int | None, category: str) -> None:
        if limit is not None and estimate > limit:
            raise ContextBudgetError(
                f"Estimated {category} ({estimate} tokens) exceeds its cap ({limit})."
            )
