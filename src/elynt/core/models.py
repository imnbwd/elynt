from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCall(StrictModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "name")
    @classmethod
    def require_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Tool call id and name must not be blank.")
        return value


class Message(StrictModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class ToolDefinition(StrictModel):
    name: str
    description: str
    parameters: dict[str, Any]

    @field_validator("name")
    @classmethod
    def require_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Tool name must not be blank.")
        return value


class ModelRequest(StrictModel):
    messages: list[Message]
    tools: list[ToolDefinition] = Field(default_factory=list)
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None


class Usage(StrictModel):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class ModelResponse(StrictModel):
    message: Message
    finish_reason: str | None = None
    usage: Usage | None = None


class ModelStreamEvent(StrictModel):
    kind: Literal["text_delta", "response"]
    delta: str | None = None
    response: ModelResponse | None = None


class ToolResult(StrictModel):
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class Memory(StrictModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    # Legacy records remain inaccessible unless the caller explicitly opts into this scope.
    scope: str = Field(default="__legacy__", min_length=1)
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("scope")
    @classmethod
    def require_scope(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Memory scope must not be blank.")
        return value


class Session(StrictModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    agent_name: str
    # None is the legacy, explicitly unscoped single-tenant mode.
    owner_scope: str | None = Field(default=None, frozen=True)
    memory_scope: str | None = Field(default=None, frozen=True)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("agent_name")
    @classmethod
    def require_agent_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Session agent name must not be blank.")
        return value

    @field_validator("owner_scope", "memory_scope")
    @classmethod
    def require_optional_scope(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Session scope must not be blank.")
        return value


class RunContext(StrictModel):
    run_id: str
    session_id: str
    agent_name: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunMetrics(StrictModel):
    """Aggregate run telemetry. Unknown usage/cost is never represented as zero."""

    model_attempts: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    model_retries: int = Field(default=0, ge=0)
    summary_calls: int = Field(default=0, ge=0)
    summary_failures: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    tool_errors: int = Field(default=0, ge=0)
    duration_ms: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    model_usage: Usage = Field(default_factory=Usage)
    summary_usage: Usage = Field(default_factory=Usage)
    usage_complete: bool = True
    model_cost_usd: Decimal | None = None
    summary_cost_usd: Decimal | None = None
    total_cost_usd: Decimal | None = None


class ContextReport(StrictModel):
    step: int = Field(ge=1)
    estimated_input_tokens: int = Field(ge=0)
    estimated_tool_tokens: int = Field(ge=0)
    estimated_message_tokens_by_role: dict[str, int] = Field(default_factory=dict)
    message_count: int = Field(ge=0)
    tool_count: int = Field(ge=0)
    removed_messages: int = Field(ge=0)
    memories_retrieved: int = Field(ge=0)
    skills_loaded: list[str] = Field(default_factory=list)


class RunResult(StrictModel):
    run_id: str
    session_id: str
    output: str
    steps: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    usage: Usage = Field(default_factory=Usage)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    status: Literal["completed"] = "completed"
    context_report: ContextReport | None = None
    # The application provides the model class; persisted events retain only
    # the raw JSON string in output, not this live validated object.
    structured_output: BaseModel | None = Field(default=None, exclude=True)


class RunRecord(StrictModel):
    run_id: str
    session_id: str
    status: Literal["running", "completed", "failed", "cancelled"]
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None


class RunEvent(StrictModel):
    type: str
    run_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    data: dict[str, Any] = Field(default_factory=dict)
    result: RunResult | None = None


class RunInspection(StrictModel):
    run: RunRecord
    events: list[RunEvent] = Field(default_factory=list)
    next_offset: int | None = Field(default=None, ge=0)
