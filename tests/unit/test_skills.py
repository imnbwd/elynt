from pathlib import Path

import pytest

from elynt.core.exceptions import SkillNotFoundError
from elynt.skills import SkillRegistry


def test_skill_discovery_and_progressive_loading(tmp_path: Path):
    skill_dir = tmp_path / "research"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: research\ndescription: Careful research workflow\n---\n"
        "# Research\n\nVerify claims and cite reliable sources.\n",
        encoding="utf-8",
    )
    registry = SkillRegistry([tmp_path])
    discovered = registry.discover()
    assert discovered[0].name == "research"
    assert discovered[0].instructions == ""

    loaded = registry.load("research")
    assert "Verify claims" in loaded.instructions


def test_missing_skill_raises(tmp_path: Path):
    with pytest.raises(SkillNotFoundError):
        SkillRegistry([tmp_path]).load("missing")



def test_discover_removes_deleted_skills_and_load_refreshes_cache(tmp_path: Path):
    skill = tmp_path / "demo" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("# Demo\nInitial instructions", encoding="utf-8")

    registry = SkillRegistry([tmp_path])
    assert [item.name for item in registry.discover()] == ["demo"]
    skill.unlink()
    assert registry.discover() == []
    with pytest.raises(SkillNotFoundError):
        registry.load("demo")

    skill.write_text("# Demo\nUpdated instructions", encoding="utf-8")
    assert "Updated" in registry.load("demo").instructions


def test_discover_duplicate_does_not_poison_index(tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
    (first / "SKILL.md").write_text(
        "---\nname: demo\n---\nFirst instructions", encoding="utf-8"
    )
    registry = SkillRegistry([tmp_path])
    registry.discover()
    (second / "SKILL.md").write_text(
        "---\nname: demo\n---\nSecond instructions", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        registry.discover()
    assert "First instructions" in registry.load("demo").instructions
    (second / "SKILL.md").unlink()
    assert [item.name for item in registry.discover()] == ["demo"]


def test_cached_skill_metadata_rename_is_reflected(tmp_path: Path):
    skill = tmp_path / "item" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("---\nname: before\n---\nInstructions", encoding="utf-8")
    registry = SkillRegistry([tmp_path])
    registry.discover()

    skill.write_text("---\nname: after\n---\nInstructions", encoding="utf-8")
    with pytest.raises(SkillNotFoundError):
        registry.load("before")
    assert registry.load("after").name == "after"


def test_skill_instructions_are_loaded_fresh(tmp_path: Path):
    skill = tmp_path / "item" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("# First\nInitial", encoding="utf-8")
    registry = SkillRegistry([tmp_path])
    registry.discover()
    skill.write_text("# Second\nRevised", encoding="utf-8")
    assert registry.load("item").instructions.endswith("Revised")
