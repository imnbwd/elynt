from __future__ import annotations

from decimal import Decimal

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.exceptions import ProviderError, RetryableProviderError
from elynt.core.models import Message, ModelRequest, ModelResponse, RunResult, ToolCall, Usage
from elynt.models.base import BaseModelProvider
from elynt.observability import RunMetricsRecorder, StaticCostCalculator, TokenPrices
from elynt.runtime import ModelContextSummarizer
from elynt.runtime.events import EventBus
from elynt.sessions import InMemorySessionStore, InMemorySummaryStore
from elynt.tools import tool


def prices() -> StaticCostCalculator:
    return StaticCostCalculator(
        {
            "agent-model": TokenPrices(Decimal("2"), Decimal("6")),
            "summary-model": TokenPrices(Decimal("1"), Decimal("4")),
        }
    )


class CharacterEstimator:
    def estimate(self, messages, tools) -> int:
        return sum(len(item.model_dump_json()) for item in [*messages, *tools])


@tool
def calculate(value: int) -> int:
    """Double the input."""
    return value * 2


class MeteredModel(BaseModelProvider):
    def __init__(self, responses: list[ModelResponse], model: str = "agent-model") -> None:
        self.model = model
        self.responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return self.responses.pop(0)


def test_pricing_and_legacy_result_compatibility():
    cost = prices()
    usage = Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    assert cost.estimate_usd("agent-model", usage) == Decimal("0.00032")
    assert cost.estimate_usd("other", usage) is None
    assert cost.estimate_usd(None, usage) is None
    with pytest.raises(ValueError, match="non-negative"):
        TokenPrices(Decimal("-1"), Decimal("1"))
    with pytest.raises(ValueError, match="finite"):
        TokenPrices(Decimal("NaN"), Decimal("1"))
    legacy = RunResult(run_id="r", session_id="s", output="", steps=1, tool_calls=0)
    assert legacy.metrics.total_cost_usd is None
    assert legacy.metrics.model_calls == 0


@pytest.mark.asyncio
async def test_agent_model_and_tool_metrics_do_not_capture_payloads():
    provider = MeteredModel([
        ModelResponse(
            message=Message(role="assistant", tool_calls=[
                ToolCall(id="tool-1", name="calculate", arguments={"value": 7})
            ]),
            usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        ),
        ModelResponse(
            message=Message(role="assistant", content="14"),
            usage=Usage(prompt_tokens=40, completion_tokens=30, total_tokens=70),
        ),
    ])
    bus = EventBus()
    recorder = RunMetricsRecorder()
    events = []
    bus.subscribe(recorder)
    bus.subscribe(events.append)
    runtime = AgentRuntime(model=provider, cost_calculator=prices(), event_bus=bus)
    result = await runtime.run(
        Agent(name="calculator", instructions="Calculate.", tools=[calculate]), "Double 7."
    )
    m = result.metrics
    assert result.usage == Usage(prompt_tokens=140, completion_tokens=50, total_tokens=190)
    assert m.model_usage == result.usage
    assert m.model_attempts == m.model_calls == 2
    assert m.model_retries == 0 and m.tool_calls == 1 and m.tool_errors == 0
    assert m.summary_calls == 0 and m.usage_complete
    assert m.model_cost_usd == Decimal("0.00058")
    assert m.summary_cost_usd == Decimal("0")
    assert m.total_cost_usd == Decimal("0.00058")
    assert m.duration_ms >= 0
    stored = recorder.metrics_for(result.run_id)
    assert stored is not None and stored.total_cost_usd == m.total_cost_usd
    assert len([event for event in events if event.type == "model.responded"]) == 2
    for event in events:
        if event.type in {"model.responded", "tool.completed"}:
            assert "Double 7" not in str(event.data)
            assert "content" not in event.data
            assert event.data["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_summary_model_usage_and_cost_are_accounted_separately():
    model = MeteredModel([
        ModelResponse(
            message=Message(role="assistant", content="A" * 280),
            usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        ),
        ModelResponse(
            message=Message(role="assistant", content="Done"),
            usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        ),
    ])
    summarizer = MeteredModel([
        ModelResponse(
            message=Message(role="assistant", content="Earlier facts."),
            usage=Usage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
        )
    ], model="summary-model")
    bus = EventBus()
    events = []
    bus.subscribe(events.append)
    runtime = AgentRuntime(
        model=model,
        summarizer=ModelContextSummarizer(summarizer),
        session_store=InMemorySessionStore(),
        summary_store=InMemorySummaryStore(),
        token_estimator=CharacterEstimator(),
        cost_calculator=prices(),
        event_bus=bus,
        config=RuntimeConfig(
            max_context_tokens=500, max_tokens=40, summary_max_batch_tokens=2000
        ),
    )
    agent = Agent("assistant", "Be accurate.")
    first = await runtime.run(agent, "First question")
    second = await runtime.run(agent, "Second question", session_id=first.session_id)
    assert first.metrics.summary_calls == 0
    assert second.usage.total_tokens == 120
    assert second.metrics.model_usage.total_tokens == 120
    assert second.metrics.summary_usage.total_tokens == 60
    assert second.metrics.summary_calls == 1
    assert second.metrics.model_cost_usd == Decimal("0.00032")
    assert second.metrics.summary_cost_usd == Decimal("0.00009")
    assert second.metrics.total_cost_usd == Decimal("0.00041")
    observed = [event for event in events if event.type == "summary.model_called"]
    assert len(observed) == 1
    assert observed[0].data["model"] == "summary-model"
    assert observed[0].data["usage"]["total_tokens"] == 60
    assert observed[0].data["cost_usd"] == "0.00009"
    assert "Earlier facts" not in str(observed[0].data)


@pytest.mark.asyncio
async def test_missing_usage_is_not_misrepresented_as_zero_cost():
    provider = MeteredModel([ModelResponse(message=Message(role="assistant", content="Hi"))])
    result = await AgentRuntime(model=provider, cost_calculator=prices()).run(
        Agent("a", "Help"), "Hello"
    )
    assert result.metrics.model_calls == 1
    assert result.metrics.usage_complete is False
    assert result.metrics.model_cost_usd is None
    assert result.metrics.total_cost_usd is None


class FlakyModel(BaseModelProvider):
    model = "agent-model"

    def __init__(self) -> None:
        self.attempts = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.attempts += 1
        if self.attempts == 1:
            raise RetryableProviderError("transient")
        return ModelResponse(
            message=Message(role="assistant", content="Recovered"),
            usage=Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        )


@pytest.mark.asyncio
async def test_retryable_failed_attempt_makes_cost_incomplete():
    model = FlakyModel()
    result = await AgentRuntime(
        model=model,
        cost_calculator=prices(),
        config=RuntimeConfig(retry_initial_delay=0),
    ).run(Agent("a", "Help"), "Hi")
    assert model.attempts == 2
    assert result.metrics.model_attempts == 2
    assert result.metrics.model_retries == 1
    assert result.metrics.model_calls == 1
    assert result.metrics.model_usage.total_tokens == 7
    assert result.metrics.usage_complete is False
    assert result.metrics.total_cost_usd is None


class FailedModel(BaseModelProvider):
    model = "agent-model"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        raise ProviderError("unavailable")


@pytest.mark.asyncio
async def test_failed_run_exposes_partial_metrics_to_recorder():
    recorder = RunMetricsRecorder()
    bus = EventBus()
    bus.subscribe(recorder)
    runtime = AgentRuntime(model=FailedModel(), event_bus=bus)
    with pytest.raises(ProviderError):
        await runtime.run(Agent("a", "Help"), "Hi")
    assert len(recorder._metrics) == 1
    m = next(iter(recorder._metrics.values()))
    assert m.model_attempts == 1
    assert m.model_calls == 0
    assert m.usage_complete is False
    assert m.total_cost_usd is None
