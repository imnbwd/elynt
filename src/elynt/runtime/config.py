"""Validated, immutable configuration for an Elynt runtime instance."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from elynt.runtime.budget import ExecutionBudget
from elynt.runtime.context_limits import ContextLimits


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    max_steps: int = 8
    max_tool_calls: int = 16
    timeout: float = 120.0
    tool_timeout: float = 30.0
    max_history_messages: int = 50
    stream_buffer_size: int = 64
    # Optional total context window; includes input, tools, and reserved output.
    max_context_tokens: int | None = None
    reserved_output_tokens: int = 512
    summary_trigger_ratio: float = 0.9
    summary_keep_last_turns: int = 1
    summary_max_batch_tokens: int = 2048
    summary_max_chars: int = 4000
    max_tool_output_chars: int = 12_000
    max_model_attempts: int = 3
    retry_initial_delay: float = 0.5
    retry_max_delay: float = 4.0
    temperature: float | None = None
    max_tokens: int | None = None
    budget: ExecutionBudget | None = None
    memory_limit: int = 5
    memory_token_budget: int | None = None
    context_limits: ContextLimits | None = None
    report_context: bool = False
    artifact_max_chars: int = 0

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.max_tool_calls < 0:
            raise ValueError("max_steps must be positive and max_tool_calls cannot be negative.")
        if any(not isfinite(value) or value <= 0 for value in (
            self.timeout, self.tool_timeout
        )):
            raise ValueError("Timeout values must be finite and greater than zero.")
        if self.memory_token_budget is not None and self.memory_token_budget < 1:
            raise ValueError("Memory token budget must be positive.")
        if self.memory_limit < 1 or self.artifact_max_chars < 0:
            raise ValueError("Invalid memory or artifact capacity.")
        if self.max_history_messages < 1:
            raise ValueError("max_history_messages must be at least one.")
        if self.stream_buffer_size < 1:
            raise ValueError("stream_buffer_size must be positive.")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be positive when provided.")
        if self.reserved_output_tokens < 1:
            raise ValueError("reserved_output_tokens must be positive.")
        if self.max_context_tokens is not None:
            reserve = self.max_tokens or self.reserved_output_tokens
            if self.max_context_tokens <= reserve:
                raise ValueError("max_context_tokens must exceed reserved output tokens.")
        if not isfinite(self.summary_trigger_ratio) or not 0 < self.summary_trigger_ratio <= 1:
            raise ValueError("summary_trigger_ratio must be finite and in (0, 1].")
        if self.summary_keep_last_turns < 1:
            raise ValueError("summary_keep_last_turns must be positive.")
        if self.summary_max_batch_tokens < 1 or self.summary_max_chars < 1:
            raise ValueError("Summary size limits must be positive.")
        if self.max_tool_output_chars < 64:
            raise ValueError("max_tool_output_chars must be at least 64.")
        if self.max_model_attempts < 1:
            raise ValueError("max_model_attempts must be positive.")
        if (
            not isfinite(self.retry_initial_delay)
            or not isfinite(self.retry_max_delay)
            or self.retry_initial_delay < 0
            or self.retry_max_delay < self.retry_initial_delay
        ):
            raise ValueError("Provider retry delays must be finite and nonnegative.")
        if self.temperature is not None and not isfinite(self.temperature):
            raise ValueError("temperature must be finite when provided.")

