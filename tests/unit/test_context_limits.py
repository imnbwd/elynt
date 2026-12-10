import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.exceptions import ContextBudgetError
from elynt.core.models import Message, ModelResponse, ToolCall
from elynt.runtime import BudgetProgress, ContextLimits, ExecutionBudget
from elynt.runtime.context import HeuristicTokenEstimator
from tests.conftest import ScriptedProvider


def test_category_history_cap_preserves_complete_current_tool_chain():
    estimator = HeuristicTokenEstimator()
    call = ToolCall(id="new", name="lookup")
    messages = [
        Message(role="system", content="Instructions"),
        Message(role="user", content="Old" * 300),
        Message(role="assistant", content="Old reply"),
        Message(role="user", content="Current"),
        Message(role="assistant", tool_calls=[call]),
        Message(role="tool", tool_call_id=call.id, name="lookup", content="Result"),
    ]
    selected, removed = ContextLimits(history_tokens=10).select(
        messages, [], estimator, prefix_size=1, has_summary=False,
    )
    assert selected == [messages[0], *messages[3:]]
    assert removed == 2
    assert len(messages) == 6


def test_category_cap_never_silently_truncates_current_turn():
    with pytest.raises(ContextBudgetError, match="current turn"):
        ContextLimits(current_turn_tokens=1).select(
            [Message(role="system", content="rules"), Message(role="user", content="query")],
            [], HeuristicTokenEstimator(), prefix_size=1, has_summary=False,
        )


async def test_context_limits_apply_without_global_context_budget():
    provider = ScriptedProvider([])
    runtime = AgentRuntime(
        provider, config=RuntimeConfig(context_limits=ContextLimits(system_tokens=1))
    )
    with pytest.raises(ContextBudgetError, match="system instructions"):
        await runtime.run(Agent("a", "Long instructions"), "query")
    assert not provider.requests


async def test_run_outcome_returns_typed_progress_only_for_budget_failure():
    provider = ScriptedProvider([])
    runtime = AgentRuntime(provider)
    outcome = await runtime.run_outcome(
        Agent("a", "Help"), "query", budget=ExecutionBudget(max_total_tokens=1)
    )
    assert isinstance(outcome, BudgetProgress)
    assert outcome.reason == "tokens"
    assert outcome.metrics.model_attempts == 0
    assert not provider.requests


async def test_run_outcome_preserves_completed_result():
    provider = ScriptedProvider([ModelResponse(message=Message(role="assistant", content="ok"))])
    result = await AgentRuntime(provider).run_outcome(Agent("a", "Help"), "query")
    assert not isinstance(result, BudgetProgress)
    assert result.output == "ok"
    assert result.status == "completed"


async def test_run_outcome_does_not_swallow_unrelated_failure():
    with pytest.raises(AssertionError):
        await AgentRuntime(ScriptedProvider([])).run_outcome(Agent("a", "Help"), "query")
