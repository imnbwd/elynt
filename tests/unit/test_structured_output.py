"""Regression tests for optional Pydantic final outputs."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, RootModel

from elynt import Agent, AgentRuntime, StructuredOutputError
from elynt.core.models import Message, ModelResponse, ModelStreamEvent, ToolCall
from elynt.sessions import InMemorySessionStore, SQLiteSessionStore
from elynt.tools import tool
from tests.conftest import ScriptedProvider


class Analysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    risk: Literal["low", "medium", "high"]
    confidence: float = Field(ge=0, le=1)


def response(
    text: str | None = None,
    calls: list[ToolCall] | None = None,
) -> ModelResponse:
    return ModelResponse(
        message=Message(role="assistant", content=text, tool_calls=calls or [])
    )


@pytest.mark.asyncio
async def test_validated_model_and_original_json_string_are_both_available():
    payload = '{"summary":"Reviewed","risk":"low","confidence":0.8}'
    provider = ScriptedProvider([response(payload)])
    runtime = AgentRuntime(provider)
    result = await runtime.run(Agent("analyst", "Analyze.", output_type=Analysis), "go")

    assert result.output == payload
    assert isinstance(result.structured_output, Analysis)
    assert result.structured_output.summary == "Reviewed"
    assert result.structured_output.confidence == 0.8
    prompt = provider.requests[0].messages[0].content or ""
    assert '"risk"' in prompt and '"confidence"' in prompt
    assert "JSON Schema" in prompt
    assert result.model_dump()["output"] == payload
    assert "structured_output" not in result.model_dump()


@pytest.mark.asyncio
async def test_tool_calls_before_validated_final_answer_remain_compatible():
    @tool
    def inspect() -> str:
        return "good"

    provider = ScriptedProvider([
        response(calls=[ToolCall(id="c1", name="inspect")]),
        response('{"summary":"Checked","risk":"medium","confidence":0.6}'),
    ])
    runtime = AgentRuntime(provider)
    agent = Agent("a", "Inspect.", tools=[inspect], output_type=Analysis)
    result = await runtime.run(agent, "go")
    assert isinstance(result.structured_output, Analysis)
    assert result.steps == 2
    history = await runtime.session_store.list_messages(result.session_id)
    assert [message.role for message in history] == [
        "user", "assistant", "tool", "assistant",
    ]
    assert len(provider.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("content", "reason"), [
    (None, "missing_content"),
    ("not-json private-value", "invalid_json"),
    ('{"summary":"x","risk":"invalid","confidence":0.8}', "schema_mismatch"),
    ('{"summary":"x","risk":"high","confidence":1.5}', "schema_mismatch"),
    ('{"summary":"x","risk":"high","confidence":0.5,"extra":42}', "schema_mismatch"),
])
async def test_invalid_final_output_is_not_persisted_or_streamed(
    content: str | None,
    reason: str,
):
    provider = ScriptedProvider([response(content)])
    store = InMemorySessionStore()
    runtime = AgentRuntime(provider, session_store=store)
    events = []
    with pytest.raises(StructuredOutputError) as raised:
        async for event in runtime.run_stream(
            Agent("a", "Help.", output_type=Analysis), "go"
        ):
            events.append(event)

    assert raised.value.reason == reason
    assert "private-value" not in str(raised.value)
    session_id = next(iter(store._sessions))
    assert [msg.role for msg in await store.list_messages(session_id)] == ["user"]
    assert next(iter(store._runs.values()))["status"] == "failed"
    validation_events = [
        e for e in events if e.type == "output.validation_failed"
    ]
    assert len(validation_events) == 1
    assert validation_events[0].data["reason"] == reason
    assert "text_delta" not in [e.type for e in events]
    assert events[-1].type == "run.failed"
    assert not runtime._active_sessions


@pytest.mark.asyncio
async def test_structured_stream_hides_unvalidated_partial_json():
    class ChunkedProvider(ScriptedProvider):
        async def stream(self, request):
            self.requests.append(request)
            yield ModelStreamEvent(kind="text_delta", delta='{"summary":')
            yield ModelStreamEvent(kind="text_delta", delta='"hi","risk":"high",')
            yield ModelStreamEvent(kind="text_delta", delta='"confidence":1}')
            yield ModelStreamEvent(
                kind="response",
                response=response('{"summary":"hi","risk":"high","confidence":1}'),
            )

    runtime = AgentRuntime(ChunkedProvider([]))
    events = [
        event async for event in runtime.run_stream(
            Agent("a", "Help.", output_type=Analysis), "go"
        )
    ]
    assert "text_delta" not in [e.type for e in events]
    assert isinstance(events[-1].result.structured_output, Analysis)
    assert events[-1].result.structured_output.summary == "hi"


@pytest.mark.asyncio
async def test_unstructured_output_keeps_existing_text_delta_events():
    runtime = AgentRuntime(ScriptedProvider([response("plain response")]))
    events = [e async for e in runtime.run_stream(Agent("a", "Help."), "go")]
    assert "text_delta" in [e.type for e in events]
    assert events[-1].result.output == "plain response"
    assert events[-1].result.structured_output is None


def test_output_type_rejects_non_pydantic_types():
    with pytest.raises(TypeError, match="BaseModel"):
        Agent("a", "Help.", output_type=dict)
    with pytest.raises(TypeError, match="BaseModel"):
        Agent("a", "Help.", output_type=Analysis(
            summary="x", risk="low", confidence=0.1,
        ))


@pytest.mark.asyncio
async def test_sqlite_events_preserve_string_not_untyped_model(tmp_path):
    payload = '{"summary":"safe","risk":"high","confidence":1}'
    store = SQLiteSessionStore(tmp_path / "runs.sqlite")
    runtime = AgentRuntime(
        ScriptedProvider([response(payload)]),
        session_store=store,
    )
    result = await runtime.run(Agent("a", "Help.", output_type=Analysis), "go")
    assert isinstance(result.structured_output, Analysis)

    saved = await store.list_events(result.run_id)
    completed = [item for item in saved if item.type == "run.completed"]
    assert len(completed) == 1
    assert completed[0].result.output == payload
    assert completed[0].result.structured_output is None
    history = await store.list_messages(result.session_id)
    assert history[-1].content == payload



@pytest.mark.asyncio
async def test_rootmodel_array_uses_json_value_instructions_and_parses_array():
    """RootModel schemas can be arrays; don't force a JSON object in the prompt."""
    class Tags(RootModel[list[str]]):
        pass

    provider = ScriptedProvider([response('["python","agents"]')])
    runtime = AgentRuntime(provider)
    result = await runtime.run(
        Agent("tagger", "Extract tags.", output_type=Tags),
        "Tag this text.",
    )

    assert result.output == '["python","agents"]'
    assert isinstance(result.structured_output, Tags)
    assert result.structured_output.root == ["python", "agents"]
    instruction = provider.requests[0].messages[0].content or ""
    assert "exactly one JSON value" in instruction
    assert "JSON object" not in instruction
    assert '"type":"array"' in instruction


@pytest.mark.asyncio
async def test_rootmodel_scalar_is_accepted_as_final_json_value():
    class Score(RootModel[int]):
        pass

    provider = ScriptedProvider([response("7")])
    result = await AgentRuntime(provider).run(
        Agent("score", "Provide a score.", output_type=Score), "Score this."
    )
    assert isinstance(result.structured_output, Score)
    assert result.structured_output.root == 7


@pytest.mark.asyncio
async def test_failed_structured_answer_allows_followup_in_same_session():
    """Keep the failed request as history, without persisting invalid assistant text."""
    provider = ScriptedProvider([
        response('{"risk":"invalid"}'),
        response('{"summary":"Recovered","risk":"low","confidence":0.9}'),
    ])
    store = InMemorySessionStore()
    session = await store.create_session("analyst")
    runtime = AgentRuntime(provider, session_store=store)
    agent = Agent("analyst", "Assess risk.", output_type=Analysis)

    with pytest.raises(StructuredOutputError, match="schema_mismatch"):
        await runtime.run(agent, "Assess this.", session_id=session.id)

    assert [msg.role for msg in await store.list_messages(session.id)] == ["user"]
    result = await runtime.run(
        agent,
        "Please provide the assessment in the required format.",
        session_id=session.id,
    )

    assert isinstance(result.structured_output, Analysis)
    assert result.session_id == session.id
    assert [msg.role for msg in await store.list_messages(session.id)] == [
        "user", "user", "assistant",
    ]
    assert [msg.role for msg in provider.requests[-1].messages if msg.role != "system"] == [
        "user", "user",
    ]
    assert sorted(run["status"] for run in store._runs.values()) == [
        "completed", "failed",
    ]


@pytest.mark.asyncio
async def test_tool_results_remain_paired_after_invalid_final_and_followup(tmp_path):
    """A follow-up must not replay tools that executed in the failed run."""
    from elynt.runtime.tool_history import inspect_tool_history

    invocations = []

    @tool
    def record(value: int) -> int:
        """Record the integer once."""
        invocations.append(value)
        return value

    provider = ScriptedProvider([
        response(calls=[ToolCall(id="call-1", name="record", arguments={"value": 7})]),
        response("not json"),
        response('{"summary":"Done","risk":"low","confidence":1}'),
    ])
    store = SQLiteSessionStore(tmp_path / "failed-then-reuse.db")
    session = await store.create_session("a")
    runtime = AgentRuntime(provider, session_store=store)
    agent = Agent("a", "Record and assess.", tools=[record], output_type=Analysis)

    with pytest.raises(StructuredOutputError, match="invalid_json"):
        await runtime.run(agent, "Record 7.", session_id=session.id)
    assert invocations == [7]
    history = await store.list_messages(session.id)
    assert [msg.role for msg in history] == ["user", "assistant", "tool"]
    assert inspect_tool_history(history).is_valid
    assert not inspect_tool_history(history).outstanding

    result = await runtime.run(agent, "Summarize the results.", session_id=session.id)
    assert isinstance(result.structured_output, Analysis)
    assert result.tool_calls == 0
    assert invocations == [7]
    assert [msg.role for msg in await store.list_messages(session.id)] == [
        "user", "assistant", "tool", "user", "assistant",
    ]
