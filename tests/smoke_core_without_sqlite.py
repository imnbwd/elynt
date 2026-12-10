"""Smoke test for an installed core-only wheel in a fresh virtual environment."""

from __future__ import annotations

import asyncio
import importlib.util
import sys

from pydantic import BaseModel

from elynt import Agent, AgentRuntime, OpenAICompatibleProvider, SkillRegistry, tool
from elynt.core.models import Message, ModelResponse
from elynt.memory import InMemoryMemoryStore
from elynt.models.base import BaseModelProvider
from elynt.sessions import InMemorySessionStore, InMemorySummaryStore


class Result(BaseModel):
    answer: str


class FakeProvider(BaseModelProvider):
    async def complete(self, request):
        return ModelResponse(message=Message(role="assistant", content='{"answer":"ok"}'))


async def main() -> None:
    assert importlib.util.find_spec("aiosqlite") is None
    assert importlib.util.find_spec("openai") is None
    assert "aiosqlite" not in sys.modules
    assert "openai" not in sys.modules
    assert SkillRegistry().discover() == []
    assert callable(tool)
    try:
        OpenAICompatibleProvider(model="example")
    except ImportError as exc:
        assert "elynt[openai]" in str(exc)
    else:
        raise AssertionError("Constructing the optional provider should require elynt[openai]")
    assert "openai" not in sys.modules

    runtime = AgentRuntime(FakeProvider())
    assert isinstance(runtime.session_store, InMemorySessionStore)
    assert isinstance(runtime.memory_store, InMemoryMemoryStore)
    assert InMemorySummaryStore() is not None

    await runtime.remember("Project uses Python.", scope="core:user")
    agent = Agent("core", "Answer briefly.", memory=True, output_type=Result)
    first = await runtime.run(agent, "What does the project use?", memory_scope="core:user")
    second = await runtime.run(
        agent, "Confirm your answer.", session_id=first.session_id, memory_scope="core:user"
    )
    assert first.structured_output is not None
    assert first.structured_output.answer == "ok"
    assert second.output == '{"answer":"ok"}'
    assert "aiosqlite" not in sys.modules

    # Star imports must not attempt to resolve unavailable SQLite adapters.
    memory_exports: dict[str, object] = {}
    session_exports: dict[str, object] = {}
    summary_exports: dict[str, object] = {}
    exec("from elynt.memory import *", memory_exports)
    exec("from elynt.sessions import *", session_exports)
    exec("from elynt.sessions.summary import *", summary_exports)
    assert "InMemoryMemoryStore" in memory_exports
    assert "InMemorySessionStore" in session_exports
    assert "InMemorySummaryStore" in summary_exports
    assert "SQLiteMemoryStore" not in memory_exports
    assert "SQLiteSessionStore" not in session_exports
    assert "SQLiteSummaryStore" not in session_exports
    assert "SQLiteSummaryStore" not in summary_exports
    assert "aiosqlite" not in sys.modules

    def assert_dependency_missing(module: str, name: str) -> None:
        try:
            exec(f"from {module} import {name}", {})
        except ImportError as exc:
            assert "elynt[sqlite]" in str(exc), (module, name, str(exc))
        else:
            raise AssertionError(f"{module}.{name} should require elynt[sqlite]")

    for module, name in (
        ("elynt.memory", "SQLiteMemoryStore"),
        ("elynt.sessions", "SQLiteSessionStore"),
        ("elynt.sessions", "SQLiteSummaryStore"),
        ("elynt.sessions.summary", "SQLiteSummaryStore"),
        ("elynt.memory.sqlite", "SQLiteMemoryStore"),
        ("elynt.sessions.sqlite", "SQLiteSessionStore"),
        ("elynt.sessions.sqlite_summary", "SQLiteSummaryStore"),
    ):
        assert_dependency_missing(module, name)


if __name__ == "__main__":
    asyncio.run(main())
