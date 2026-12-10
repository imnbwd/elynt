import pytest

from elynt import SkillRegistry


def test_skill_resources_are_read_only_and_bounded(tmp_path):
    root = tmp_path / "review"
    root.mkdir()
    (root / "SKILL.md").write_text("Review instructions.")
    refs = root / "references"
    refs.mkdir()
    (refs / "guide.md").write_text("Useful guide.")
    registry = SkillRegistry([tmp_path])
    assert registry.read_resource("review", "references/guide.md") == "Useful guide."
    with pytest.raises(ValueError):
        registry.read_resource("review", "../private.txt")
    with pytest.raises(ValueError):
        registry.read_resource("review", "SKILL.md")
    (refs / "large.txt").write_text("x" * 64001)
    with pytest.raises(ValueError):
        registry.read_resource("review", "references/large.txt")
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    (refs / "outside.txt").symlink_to(outside)
    with pytest.raises(ValueError):
        registry.read_resource("review", "references/outside.txt")
