from decimal import Decimal

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.models import Message, ModelResponse, Usage
from elynt.core.verification import OutcomeVerificationError
from elynt.runtime.budget import BudgetExceededError, ExecutionBudget
from tests.conftest import ScriptedProvider


def test_budget_cannot_loosen_defaults():
    default = ExecutionBudget(max_model_calls=2, max_cost_usd=Decimal("0.10"))
    effective = default.restrict(ExecutionBudget(max_model_calls=9, max_tool_calls=3))
    assert effective.max_model_calls == 2
    assert effective.max_tool_calls == 3
    assert effective.max_cost_usd == Decimal("0.10")


async def test_unknown_cost_fails_before_provider():
    provider = ScriptedProvider([])
    runtime = AgentRuntime(model=provider)
    with pytest.raises(BudgetExceededError, match="unknown_cost"):
        await runtime.run(
            Agent("a", "Answer"), "test",
            budget=ExecutionBudget(max_cost_usd=Decimal("0.01")),
        )
    assert not provider.requests


async def test_verified_outcome_and_per_run_budget():
    async def verify(result, context):
        return result.output == "accepted" and context.agent_name == "a"

    provider = ScriptedProvider([
        ModelResponse(
            message=Message(role="assistant", content="accepted"),
            usage=Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        ),
    ])
    runtime = AgentRuntime(
        model=provider, config=RuntimeConfig(budget=ExecutionBudget(max_model_calls=1))
    )
    result = await runtime.run(Agent("a", "Answer", verifier=verify), "test")
    assert result.output == "accepted"
    assert len(provider.requests) == 1


async def test_rejected_outcome():
    async def reject(result, context):
        return False

    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", content="bad")),
    ])
    runtime = AgentRuntime(model=provider)
    with pytest.raises(OutcomeVerificationError):
        await runtime.run(Agent("a", "Answer", verifier=reject), "test")
