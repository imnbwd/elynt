"""Executable, no-API-key regression for the full public Agent example."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from examples.structured_release_agent import ReleaseReport, run_demo

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "structured_release_agent.py"
)


@pytest.mark.asyncio
async def test_offline_example_runs_tool_skill_memory_and_typed_multiturn_session(
    capsys: pytest.CaptureFixture[str],
):
    first, second = await run_demo()

    assert first.steps == 2
    assert first.tool_calls == 1
    assert second.steps == 1
    assert second.tool_calls == 0
    assert first.session_id == second.session_id

    report = first.structured_output
    assert isinstance(report, ReleaseReport)
    assert report.project == "DemoApp"
    assert report.decision == "hold"
    assert report.risk_level == "high"
    assert len(report.blockers) == 2
    assert second.structured_output is not None
    assert second.structured_output.decision == "hold"

    log = capsys.readouterr().out
    assert "[skill.loaded] release-review" in log
    assert "[memory.retrieved]" in log
    assert "[tool.started] get_release_snapshot" in log
    assert "[tool.completed] error=False" in log
    assert "Same session: True" in log
    assert "simulated release data" in log


def test_offline_cli_works_from_an_unrelated_working_directory(tmp_path: Path):
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    process = subprocess.run(
        [sys.executable, str(EXAMPLE)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert "[skill.loaded] release-review" in process.stdout
    assert "Same session: True" in process.stdout


@pytest.mark.asyncio
async def test_live_mode_without_api_key_reports_clear_configuration_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Set OPENAI_API_KEY"):
        await run_demo(live=True)
