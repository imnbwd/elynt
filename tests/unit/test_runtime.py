import asyncio

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.exceptions import RuntimeLimitError, RunTimeoutError, SessionBusyError
from elynt.core.models import Message, ModelResponse, ToolCall
from elynt.memory import InMemoryMemoryStore
from elynt.models.base import BaseModelProvider
from elynt.sessions import InMemorySessionStore
from elynt.tools import tool
from tests.conftest import ScriptedProvider


@tool
def add(left: int, right: int) -> int:
    """Add two numbers."""
    return left + right


@pytest.mark.asyncio
async def test_agent_loop_executes_tool_then_returns_final_response():
    provider = ScriptedProvider(
        [
            ModelResponse(
                message=Message(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="call-1",
                            name="add",
                            arguments={"left": 4, "right": 7},
                        )
                    ],
                )
            ),
            ModelResponse(
                message=Message(role="assistant", content="The answer is 11.")
            ),
        ]
    )
    store = InMemorySessionStore()
    runtime = AgentRuntime(model=provider, session_store=store)
    agent = Agent(
        name="calculator",
        instructions="Use tools for calculations.",
        tools=[add],
    )

    result = await runtime.run(agent, "Add 4 and 7.")

    assert result.output == "The answer is 11."
    assert result.steps == 2
    assert result.tool_calls == 1
    assert len(provider.requests) == 2
    messages = await store.list_messages(result.session_id)
    assert [item.role for item in messages] == ["user", "assistant", "tool", "assistant"]


@pytest.mark.asyncio
async def test_run_stream_emits_lifecycle_and_text_events(scripted_provider):
    runtime = AgentRuntime(model=scripted_provider)
    agent = Agent(name="assistant", instructions="Be helpful.")
    events = [event async for event in runtime.run_stream(agent, "Say hello.")]
    event_types = [event.type for event in events]
    assert event_types[0] == "run.started"
    assert "model.requested" in event_types
    assert "text_delta" in event_types
    assert event_types[-1] == "run.completed"
    assert events[-1].result is not None
    assert events[-1].result.output == "Hello from Elynt."


@pytest.mark.asyncio
async def test_runtime_enforces_step_limit():
    provider = ScriptedProvider(
        [
            ModelResponse(
                message=Message(
                    role="assistant",
                    tool_calls=[ToolCall(name="add", arguments={"left": 1, "right": 1})],
                )
            )
        ]
    )
    runtime = AgentRuntime(model=provider, config=RuntimeConfig(max_steps=1))
    agent = Agent(name="calculator", instructions="Use tools.", tools=[add])
    with pytest.raises(RuntimeLimitError, match="max_steps"):
        await runtime.run(agent, "Keep calculating.")


@pytest.mark.asyncio
async def test_session_is_reused_across_runs():
    provider = ScriptedProvider(
        [
            ModelResponse(message=Message(role="assistant", content="First answer.")),
            ModelResponse(message=Message(role="assistant", content="Second answer.")),
        ]
    )
    store = InMemorySessionStore()
    runtime = AgentRuntime(model=provider, session_store=store)
    agent = Agent(name="assistant", instructions="Be helpful.")

    first = await runtime.run(agent, "First question.")
    second = await runtime.run(agent, "Second question.", session_id=first.session_id)

    assert second.session_id == first.session_id
    assert any(message.content == "First question." for message in provider.requests[1].messages)


@pytest.mark.asyncio
async def test_relevant_memory_is_added_to_context():
    provider = ScriptedProvider(
        [ModelResponse(message=Message(role="assistant", content="Python 3.12."))]
    )
    memory = InMemoryMemoryStore()
    runtime = AgentRuntime(model=provider, memory_store=memory)
    await runtime.remember("The project uses Python 3.12 and uv.", scope="project-a")
    agent = Agent(name="assistant", instructions="Answer accurately.", memory=True)

    await runtime.run(
        agent, "Which Python version does the project use?", memory_scope="project-a"
    )

    messages = provider.requests[0].messages
    assert "Python 3.12" not in (messages[0].content or "")
    assert "Python 3.12" in (messages[1].content or "")
    assert messages[1].role == "user"


@pytest.mark.asyncio
async def test_memory_enabled_run_requires_explicit_scope(scripted_provider):
    runtime = AgentRuntime(model=scripted_provider)
    agent = Agent(name="assistant", instructions="Be helpful.", memory=True)
    with pytest.raises(ValueError, match="memory_scope"):
        await runtime.run(agent, "Hello")


class BlockingProvider(BaseModelProvider):
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, request):
        self.entered.set()
        await self.release.wait()
        return ModelResponse(message=Message(role="assistant", content="Done."))


@pytest.mark.asyncio
async def test_same_session_rejects_overlapping_runs():
    provider = BlockingProvider()
    store = InMemorySessionStore()
    session = await store.create_session("assistant")
    runtime = AgentRuntime(model=provider, session_store=store)
    agent = Agent(name="assistant", instructions="Be helpful.")
    task = asyncio.create_task(runtime.run(agent, "First", session_id=session.id))
    try:
        await asyncio.wait_for(provider.entered.wait(), timeout=1)
        with pytest.raises(SessionBusyError):
            await runtime.run(agent, "Second", session_id=session.id)
    finally:
        provider.release.set()
        await task

    messages = await store.list_messages(session.id)
    assert [message.role for message in messages] == ["user", "assistant"]


@pytest.mark.asyncio
async def test_closing_stream_releases_session_and_persists_cancel(scripted_provider):
    store = InMemorySessionStore()
    runtime = AgentRuntime(model=scripted_provider, session_store=store)
    agent = Agent(name="assistant", instructions="Be helpful.")
    stream = runtime.run_stream(agent, "Hello")
    started = await anext(stream)
    assert started.type == "run.started"
    await stream.aclose()
    events = await store.list_events(started.run_id)
    assert events[-1].type == "run.cancelled"
    # A cancelled run must not block a subsequent run in the same session.
    result = await runtime.run(agent, "Hello again", session_id=started.data["session_id"])
    assert result.output == "Hello from Elynt."


@pytest.mark.asyncio
async def test_run_timeout_marks_failed_and_releases_session():
    class SlowProvider(BaseModelProvider):
        async def complete(self, request):
            await asyncio.sleep(0.05)
            return ModelResponse(message=Message(role="assistant", content="Late."))

    store = InMemorySessionStore()
    runtime = AgentRuntime(
        model=SlowProvider(),
        session_store=store,
        config=RuntimeConfig(timeout=0.01),
    )
    agent = Agent(name="assistant", instructions="Be helpful.")
    with pytest.raises(RunTimeoutError):
        await runtime.run(agent, "Hello")
    assert next(iter(store._runs.values()))["status"] == "failed"


@pytest.mark.asyncio
async def test_text_deltas_are_not_persisted(scripted_provider):
    store = InMemorySessionStore()
    runtime = AgentRuntime(model=scripted_provider, session_store=store)
    agent = Agent(name="assistant", instructions="Be helpful.")
    events = [event async for event in runtime.run_stream(agent, "Hello")]
    assert any(event.type == "text_delta" for event in events)
    persisted = await store.list_events(events[0].run_id)
    assert "text_delta" not in [event.type for event in persisted]
    assert persisted[-1].type == "run.completed"
