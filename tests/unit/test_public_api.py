"""Keep the small application-facing import surface stable."""

from __future__ import annotations

import elynt
from elynt import Agent, AgentRuntime, OpenAICompatibleProvider, SkillRegistry, tool
from elynt.core.agent import Agent as InternalAgent
from elynt.models import OpenAICompatibleProvider as ModelProvider
from elynt.runtime import AgentRuntime as RuntimeFacade
from elynt.skills import SkillRegistry as Registry
from elynt.tools import tool as tool_decorator


def test_top_level_imports_reexport_original_objects() -> None:
    assert Agent is InternalAgent
    assert AgentRuntime is RuntimeFacade
    assert OpenAICompatibleProvider is ModelProvider
    assert SkillRegistry is Registry
    assert tool is tool_decorator


def test_small_explicit_public_api() -> None:
    assert set(elynt.__all__) == {
        "Agent",
        "AgentRuntime",
        "OpenAICompatibleProvider",
        "RunEvent",
        "RunResult",
        "RuntimeConfig",
        "SkillRegistry",
        "StructuredOutputError",
        "tool",
        "__version__",
    }
    # Optional storage and MCP implementations are available only in feature namespaces.
    assert "SQLiteMemoryStore" not in elynt.__all__
    assert "load_mcp_tools" not in elynt.__all__


async def test_top_level_tool_decorator_is_runnable() -> None:
    @tool
    def add(left: int, right: int) -> int:
        """Add two numbers."""
        return left + right

    assert (await add.invoke({"left": 12, "right": 30})) == 42
