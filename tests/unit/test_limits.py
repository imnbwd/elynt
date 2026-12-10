import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.models import Message, ModelResponse, ToolCall
from tests.conftest import ScriptedProvider


@pytest.mark.asyncio
async def test_tool_call_limit_returns_error_tool_result_without_breaking_history():
    provider = ScriptedProvider(
        [
            ModelResponse(
                message=Message(
                    role="assistant",
                    tool_calls=[ToolCall(name="unavailable", arguments={})],
                )
            ),
            ModelResponse(message=Message(role="assistant", content="I could not run that tool.")),
        ]
    )
    runtime = AgentRuntime(model=provider, config=RuntimeConfig(max_tool_calls=0))
    agent = Agent(name="assistant", instructions="Use tools when needed.")

    result = await runtime.run(agent, "Try the tool.")
    assert result.output == "I could not run that tool."
    assert result.tool_calls == 0
    assert provider.requests[1].messages[-1].role == "tool"


@pytest.mark.asyncio
async def test_empty_user_message_is_rejected(scripted_provider):
    runtime = AgentRuntime(model=scripted_provider)
    agent = Agent(name="assistant", instructions="Be helpful.")
    with pytest.raises(ValueError, match="must not be empty"):
        await runtime.run(agent, "   ")
