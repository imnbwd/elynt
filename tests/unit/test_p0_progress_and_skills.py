import pytest

from elynt import Agent, AgentRuntime, SkillRegistry
from elynt.runtime.budget import BudgetExceededError, ExecutionBudget
from elynt.runtime.capabilities import build_registry
from tests.conftest import ScriptedProvider


async def test_budget_exception_exposes_incomplete_progress():
    runtime = AgentRuntime(ScriptedProvider([]))
    with pytest.raises(BudgetExceededError) as error:
        await runtime.run(
            Agent("a", "Help"), "A long question",
            budget=ExecutionBudget(max_total_tokens=1),
        )
    progress = error.value.progress
    assert progress is not None
    assert progress.metrics.model_attempts == 0
    assert progress.run_id and progress.session_id


async def test_skill_lookup_filters_allowlist_and_revision_changes(tmp_path):
    for name in ("review", "private"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Code review\n---\nInstructions",
            encoding="utf-8",
        )
    source = SkillRegistry([tmp_path])
    agent = Agent("a", "Help", skills=["review"], dynamic_skills=True)
    registry = build_registry(agent, "review", source)
    matches = await registry.get("elynt_find_skills").invoke({"query": "code review"})
    assert [item["name"] for item in matches] == ["review"]
    original = source.load("review").revision
    assert original is not None
    (tmp_path / "review" / "SKILL.md").write_text("Updated", encoding="utf-8")
    assert source.load("review").revision != original
