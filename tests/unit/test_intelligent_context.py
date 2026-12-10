from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.models import Message, ModelResponse, ToolCall
from elynt.runtime.artifacts import InMemoryArtifactStore
from elynt.runtime.capabilities import build_registry
from tests.conftest import ScriptedProvider


def test_dynamic_registry_only_activates_declared_tools():
    def weather(city: str) -> str:
        """Get weather for a city."""
        return city

    def invoice() -> str:
        """Fetch invoice."""
        return "invoice"

    agent = Agent("a", "Help", tools=[weather, invoice], dynamic_tools=True)
    registry = build_registry(agent, "weather", None)
    assert set(registry.names) == {"weather", "elynt_find_tools"}


async def test_discovery_adds_schema_for_next_request():
    def invoice() -> str:
        """Fetch invoice."""
        return "invoice"

    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", tool_calls=[
            ToolCall(name="elynt_find_tools", arguments={"query": "invoice"})
        ])),
        ModelResponse(message=Message(role="assistant", content="done")),
    ])
    runtime = AgentRuntime(provider, config=RuntimeConfig(report_context=True))
    result = await runtime.run(
        Agent("a", "Help", tools=[invoice], dynamic_tools=True), "Please help"
    )
    assert [d.name for d in provider.requests[0].tools] == ["elynt_find_tools"]
    assert "invoice" in [d.name for d in provider.requests[1].tools]
    assert result.context_report is not None
    assert result.context_report.tool_count == 2


def test_artifact_store_is_bounded_and_run_local():
    store = InMemoryArtifactStore(10)
    artifact = store.put("abcdefgh")
    assert artifact is not None
    assert store.read(artifact.id, 2, 3) == "cde"
    assert store.put("xyz") is None


async def test_large_tool_result_is_referenced():
    def large() -> str:
        return "x" * 1000

    provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", tool_calls=[ToolCall(name="large")])),
        ModelResponse(message=Message(role="assistant", content="done")),
    ])
    runtime = AgentRuntime(
        provider, config=RuntimeConfig(max_tool_output_chars=128, artifact_max_chars=2000)
    )
    await runtime.run(Agent("a", "Help", tools=[large]), "Read")
    message = provider.requests[-1].messages[-1]
    assert message.role == "tool"
    assert "elynt_read_artifact" in message.content
    assert len(message.content) <= 128
