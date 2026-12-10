"""Small CLI behavior checks for local skill inspection."""

from __future__ import annotations

import pytest

from elynt.cli import main


def test_show_missing_skill_exits_with_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        ["elynt", "skills", "show", "missing", "--dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert "Skill 'missing' was not found." in str(excinfo.value.code)
