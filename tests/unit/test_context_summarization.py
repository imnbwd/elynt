from __future__ import annotations

import pytest

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.core.models import Message, ModelRequest, ModelResponse, ToolCall
from elynt.models.base import BaseModelProvider
from elynt.runtime.summarization import ContextCompactor, ModelContextSummarizer
from elynt.sessions import (
    InMemorySessionStore,
    InMemorySummaryStore,
    SQLiteSummaryStore,
    SummaryCheckpoint,
)


class CharacterEstimator:
    def estimate(self, messages, tools) -> int:
        return sum(len(message.model_dump_json()) for message in messages) + sum(
            len(tool.model_dump_json()) for tool in tools
        )


class StubSummarizer:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[tuple[list[Message], str | None]] = []
        self.fail = fail

    async def summarize(self, messages: list[Message], previous_summary: str | None) -> str:
        self.calls.append((messages, previous_summary))
        if self.fail:
            raise RuntimeError("summarization unavailable")
        questions = [m.content for m in messages if m.role == "user"]
        return (previous_summary or "") + " | " + ", ".join(q or "" for q in questions)


class StaticProvider(BaseModelProvider):
    def __init__(self, answer: str = "A" * 280) -> None:
        self.requests: list[ModelRequest] = []
        self.answer = answer

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(message=Message(role="assistant", content=self.answer))


@pytest.mark.asyncio
async def test_summary_checkpoint_keeps_full_original_history_across_runs():
    provider = StaticProvider()
    summarizer = StubSummarizer()
    sessions = InMemorySessionStore()
    summaries = InMemorySummaryStore()
    runtime = AgentRuntime(
        model=provider,
        summarizer=summarizer,
        summary_store=summaries,
        session_store=sessions,
        token_estimator=CharacterEstimator(),
        config=RuntimeConfig(
            max_context_tokens=500,
            max_tokens=40,
            summary_max_batch_tokens=2000,
        ),
    )
    agent = Agent("a", "Be accurate.")
    first = await runtime.run(agent, "first question")
    events = [
        event async for event in runtime.run_stream(
            agent, "second question", session_id=first.session_id
        )
    ]
    assert "context.summarized" in [event.type for event in events]
    checkpoint = await summaries.get(first.session_id)
    assert checkpoint is not None
    assert checkpoint.covered_messages == 2
    assert "first question" in checkpoint.summary
    assert "first question" not in [
        message.content for message in provider.requests[1].messages
        if message.content == "first question"
    ]
    assert any(
        "Historical conversation summary" in (msg.content or "")
        for msg in provider.requests[1].messages
    )
    assert [m.role for m in await sessions.list_messages(first.session_id)] == [
        "user", "assistant", "user", "assistant"
    ]

    # A fresh runtime can reuse the stored checkpoint rather than re-summarizing
    # or losing the earlier conversation.
    new_provider = StaticProvider(answer="Short.")
    other = AgentRuntime(
        model=new_provider,
        summarizer=summarizer,
        summary_store=summaries,
        session_store=sessions,
        token_estimator=CharacterEstimator(),
        config=RuntimeConfig(
            max_context_tokens=500, max_tokens=40, summary_max_batch_tokens=2000
        ),
    )
    await other.run(agent, "third question", session_id=first.session_id)
    assert any(
        "first question" in (msg.content or "")
        and "Historical conversation summary" in (msg.content or "")
        for msg in new_provider.requests[0].messages
    )


@pytest.mark.asyncio
async def test_compactor_preserves_recent_tool_pair():
    old_call = ToolCall(id="old", name="lookup")
    new_call = ToolCall(id="new", name="lookup")
    old = [
        Message(role="user", content="old question"),
        Message(role="assistant", tool_calls=[old_call]),
        Message(role="tool", name="lookup", tool_call_id="old", content="old result"),
    ]
    recent = [
        Message(role="user", content="new question"),
        Message(role="assistant", tool_calls=[new_call]),
        Message(role="tool", name="lookup", tool_call_id="new", content="new result"),
    ]
    message_list = [Message(role="system", content="system"), *old, *recent]
    summary_store = InMemorySummaryStore()
    compactor = ContextCompactor(
        StubSummarizer(), summary_store, CharacterEstimator(), max_batch_tokens=2500
    )
    desired = CharacterEstimator().estimate(
        [message_list[0], *recent], []
    ) + 60
    result = await compactor.compact(
        message_list, prefix_size=1, checkpoint=None, session_id="s",
        tools=[], target_input_tokens=desired,
    )
    assert result.summarized_messages == 3
    assert result.checkpoint.covered_messages == 3
    assert result.messages[-3:] == recent
    assert result.messages[-1].tool_call_id == new_call.id


@pytest.mark.asyncio
async def test_summary_failure_falls_back_to_whole_turn_trimming():
    provider = StaticProvider()
    sessions = InMemorySessionStore()
    summarizer = StubSummarizer(fail=True)
    runtime = AgentRuntime(
        model=provider,
        summarizer=summarizer,
        session_store=sessions,
        token_estimator=CharacterEstimator(),
        config=RuntimeConfig(max_context_tokens=500, max_tokens=40),
    )
    agent = Agent("a", "Help")
    first = await runtime.run(agent, "first")
    events = [
        item async for item in runtime.run_stream(agent, "second", session_id=first.session_id)
    ]
    assert any(item.type == "context.summary_failed" for item in events)
    assert any(item.type == "context.trimmed" for item in events)
    assert events[-1].type == "run.completed"
    assert len(await sessions.list_messages(first.session_id)) == 4


@pytest.mark.asyncio
async def test_checkpoint_store_survives_reopen_and_does_not_regress(tmp_path):
    location = tmp_path / "shared.db"
    store = SQLiteSummaryStore(location)
    one = SummaryCheckpoint(session_id="s", covered_messages=3, summary="one")
    await store.save(one)
    reopened = SQLiteSummaryStore(location)
    assert await reopened.get("s") == one
    await reopened.save(SummaryCheckpoint(session_id="s", covered_messages=2, summary="old"))
    assert await reopened.get("s") == one
    await reopened.save(SummaryCheckpoint(session_id="s", covered_messages=5, summary="new"))
    assert (await reopened.get("s")).covered_messages == 5
    assert await reopened.get("different") is None


@pytest.mark.asyncio
async def test_model_summarizer_uses_separate_provider_complete_call():
    provider = StaticProvider(answer="facts and decisions")
    summarizer = ModelContextSummarizer(provider, max_tokens=64)
    text = await summarizer.summarize(
        [Message(role="user", content="My goal is to finish it.")], previous_summary=None
    )
    assert text == "facts and decisions"
    assert provider.requests[0].max_tokens == 64
    assert "previous_summary" in (provider.requests[0].messages[-1].content or "")


def test_summarization_requires_explicit_context_budget():
    with pytest.raises(ValueError, match="max_context_tokens"):
        AgentRuntime(model=StaticProvider(), summarizer=StubSummarizer())


@pytest.mark.asyncio
async def test_checkpoint_invalidated_if_session_history_is_shorter():
    sessions = InMemorySessionStore()
    session = await sessions.create_session("a")
    await sessions.append_message(session.id, Message(role="user", content="prior"))
    store = InMemorySummaryStore()
    await store.save(
        SummaryCheckpoint(session_id=session.id, covered_messages=5, summary="stale")
    )
    provider = StaticProvider(answer="ok")
    runtime = AgentRuntime(
        model=provider, session_store=sessions, summary_store=store,
        summarizer=StubSummarizer(), token_estimator=CharacterEstimator(),
        config=RuntimeConfig(max_context_tokens=1500, max_tokens=50),
    )
    await runtime.run(Agent("a", "Be brief."), "now", session_id=session.id)
    assert all(
        "stale" not in (m.content or "") for m in provider.requests[0].messages
    )
