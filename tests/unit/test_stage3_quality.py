from __future__ import annotations

from datetime import UTC, datetime, timedelta
from math import inf, nan

import pytest
from pydantic import ValidationError

from elynt.core.models import (
    Memory,
    RunEvent,
    RunMetrics,
    RunResult,
    Session,
    ToolCall,
    ToolDefinition,
    Usage,
)
from elynt.memory.base import InMemoryMemoryStore, MemoryStore
from elynt.memory.sqlite import SQLiteMemoryStore
from elynt.models.base import BaseModelProvider, ModelProvider
from elynt.observability.recorder import RunRecorder
from elynt.skills.base import SkillSource
from elynt.skills.registry import SkillRegistry


class _CountingRanker:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def score(self, query: str, memory: Memory) -> float:
        self.seen.append(memory.id)
        return 1.0


@pytest.mark.asyncio
async def test_sqlite_memory_candidate_pool_is_hard_capped_even_for_huge_limit(tmp_path):
    ranker = _CountingRanker()
    store = SQLiteMemoryStore(
        tmp_path / "bounded.db", ranker=ranker, max_candidates=2
    )
    base = datetime(2026, 1, 1, tzinfo=UTC)
    ids: list[str] = []
    for index in range(5):
        memory = Memory(
            id=f"m{index}",
            scope="tenant-a",
            content=f"needle entry {index}",
            created_at=base + timedelta(seconds=index),
        )
        ids.append(memory.id)
        await store.save(memory)
    await store.save(
        Memory(
            id="other",
            scope="tenant-b",
            content="needle in another scope",
            created_at=base + timedelta(days=1),
        )
    )

    found = await store.search("needle", scope="tenant-a", limit=10000)

    assert [item.id for item in found] == ids[-2:][::-1]
    assert ranker.seen == ids[-2:][::-1]
    assert len(found) == 2
    assert len(await store.search("needle", scope="tenant-a", limit=0)) == 0


@pytest.mark.asyncio
async def test_sqlite_candidate_limit_keeps_relevance_ranking_within_pool(tmp_path):
    ranker = _CountingRanker()
    store = SQLiteMemoryStore(tmp_path / "rank.db", max_candidates=3, ranker=ranker)
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for index in range(5):
        await store.save(Memory(
            id=f"m{index}", scope="s", content="matched term",
            created_at=base + timedelta(minutes=index),
        ))

    found = await store.search("matched", limit=1, scope="s")

    assert len(found) == 1 and found[0].id == "m4"
    assert len(ranker.seen) == 3


def test_run_recorder_deep_copies_on_write_and_read():
    recorder = RunRecorder()
    result = RunResult(run_id="r", session_id="s", output="ok", steps=1, tool_calls=0)
    source = RunEvent(
        run_id="r", type="run.completed",
        data={"nested": {"value": [1]}}, result=result,
    )
    recorder(source)
    source.data["nested"]["value"].append(2)
    source.result.output = "mutated"

    first_read = recorder.events_for("r")
    assert first_read[0].data == {"nested": {"value": [1]}}
    assert first_read[0].result.output == "ok"

    first_read[0].data["nested"]["value"].append(3)
    first_read[0].result.output = "changed"
    second_read = recorder.events_for("r")
    assert second_read[0].data == {"nested": {"value": [1]}}
    assert second_read[0].result.output == "ok"

    recorder.clear("r")
    assert recorder.events_for("r") == []


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (Usage, {"prompt_tokens": -1}),
        (Usage, {"completion_tokens": -1}),
        (Usage, {"total_tokens": -1}),
        (RunMetrics, {"model_calls": -1}),
        (RunMetrics, {"summary_calls": -1}),
        (RunMetrics, {"tool_errors": -1}),
        (RunMetrics, {"duration_ms": -0.01}),
        (RunMetrics, {"duration_ms": inf}),
        (RunMetrics, {"duration_ms": nan}),
        (RunResult, {
            "run_id": "r", "session_id": "s", "output": "",
            "steps": -1, "tool_calls": 0,
        }),
        (RunResult, {
            "run_id": "r", "session_id": "s", "output": "",
            "steps": 0, "tool_calls": -1,
        }),
    ],
)
def test_numeric_domain_counters_must_be_finite_and_nonnegative(factory, kwargs):
    with pytest.raises(ValidationError):
        factory(**kwargs)


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (ToolCall, {"name": " "}),
        (ToolCall, {"id": "", "name": "tool"}),
        (ToolDefinition, {"name": " ", "description": "", "parameters": {}}),
        (Memory, {"scope": "\t", "content": "secret"}),
        (Session, {"agent_name": " "}),
        (Session, {"agent_name": "agent", "owner_scope": " "}),
        (Session, {"agent_name": "agent", "memory_scope": " "}),
    ],
)
def test_blank_domain_identifiers_are_rejected(factory, kwargs):
    with pytest.raises(ValidationError):
        factory(**kwargs)


def test_old_valid_models_and_protocol_adapters_stay_compatible():
    assert Usage() == Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    assert RunMetrics().duration_ms == 0
    assert RunResult(run_id="r", session_id="s", output="", steps=0, tool_calls=0)

    class _Provider(BaseModelProvider):
        async def complete(self, request):
            raise NotImplementedError

    assert isinstance(_Provider(), ModelProvider)
    assert isinstance(InMemoryMemoryStore(), MemoryStore)
    assert isinstance(SkillRegistry(), SkillSource)
