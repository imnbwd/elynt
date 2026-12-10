from decimal import Decimal

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.models import Message, ModelRequest, ModelResponse, ToolCall, Usage
from elynt.observability.metrics import RunMeter
from elynt.runtime.artifacts import FileArtifactStore
from elynt.runtime.budget import BudgetController, BudgetExceededError, ExecutionBudget
from elynt.runtime.context import ContextBuilder, HeuristicTokenEstimator
from elynt.runtime.summarization import ContextCompactor, ModelContextSummarizer
from elynt.sessions.summary import InMemorySummaryStore
from tests.conftest import ScriptedProvider


def test_file_artifacts_preserve_unicode_and_cleanup(tmp_path):
    with FileArtifactStore(8, directory=tmp_path) as store:
        artifact = store.put("你好🙂\r\nabc")
        assert artifact is not None
        assert store.read(artifact.id, 1, 4) == "好🙂\r\n"
        assert store.put("x") is None
        with pytest.raises(KeyError):
            store.read("../secret", 0, 1)
    assert list(tmp_path.iterdir()) == []


async def test_file_artifact_factory_cleanup_on_run_failure(tmp_path):
    def large() -> str:
        return "x" * 1000

    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", tool_calls=[ToolCall(name="large")])),
    ])
    runtime = AgentRuntime(
        provider,
        config=RuntimeConfig(artifact_max_chars=2000, max_tool_output_chars=128),
        artifact_store_factory=lambda capacity: FileArtifactStore(capacity, directory=tmp_path),
    )
    with pytest.raises(AssertionError):
        await runtime.run(Agent("a", "Help", tools=[large]), "Read")
    assert list(tmp_path.iterdir()) == []


def test_summary_usage_and_attempts_share_budget():
    meter = RunMeter(None)
    controller = BudgetController(
        ExecutionBudget(max_model_calls=2, max_total_tokens=1000),
        meter,
        HeuristicTokenEstimator(),
    )
    request = ModelRequest(messages=[Message(role="user", content="summary")], max_tokens=50)
    assert controller.prepare_summary(request, None) is not None
    meter.summary_call(None, Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
                       success=True)
    assert controller.prepare_summary(request, None) is None
    controller.prepare(request, None)
    meter.model_attempt()
    with pytest.raises(BudgetExceededError, match="model_calls"):
        controller.prepare(request, None)


async def test_compaction_preflight_denial_never_calls_provider():
    provider = ScriptedProvider([])
    compactor = ContextCompactor(
        ModelContextSummarizer(provider), InMemorySummaryStore(), HeuristicTokenEstimator()
    )
    messages = [
        Message(role="system", content="instructions"),
        Message(role="user", content="old question"),
        Message(role="assistant", content="old answer"),
        Message(role="user", content="new question"),
    ]
    result = await compactor.compact(
        messages, prefix_size=1, checkpoint=None, session_id="s", tools=[],
        target_input_tokens=1, prepare_request=lambda request, model: None,
    )
    assert result.summarized_messages == 0
    assert result.messages == messages
    assert not provider.requests


def test_context_role_breakdown():
    builder = ContextBuilder()
    report = builder.report(
        [Message(role="user", content="question")], [],
        step=1, removed=0, memories=0, skills=[],
    )
    assert report.estimated_message_tokens_by_role["user"] > 0
    assert report.estimated_message_tokens_by_role["tool"] == 0


def test_invalid_memory_budget():
    with pytest.raises(ValueError):
        RuntimeConfig(memory_token_budget=0)


def test_cost_budget_still_requires_known_prices():
    controller = BudgetController(
        ExecutionBudget(max_cost_usd=Decimal("0.01")), RunMeter(None),
        HeuristicTokenEstimator(),
    )
    assert controller.prepare_summary(ModelRequest(messages=[]), None) is None
