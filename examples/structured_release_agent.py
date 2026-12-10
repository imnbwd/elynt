"""End-to-end Elynt example: Tool + Skill + Memory + Session + typed final output.

Run from any working directory:
    python examples/structured_release_agent.py            # Offline, no API key
    python examples/structured_release_agent.py --live     # OpenAI-compatible API

The release snapshot is FIXED DEMO DATA in both modes, not live CI evidence.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from elynt import Agent, AgentRuntime, RunResult, SkillRegistry, StructuredOutputError, tool
from elynt.core.models import Message, ModelRequest, ModelResponse, ToolCall
from elynt.models.base import BaseModelProvider

EXAMPLES_DIR = Path(__file__).resolve().parent
MEMORY_SCOPE = "example:demoapp:release"
OWNER_SCOPE = "example:local-user"


class ReleaseReport(BaseModel):
    """Pydantic validates the final response, not the accuracy of LLM judgments."""

    model_config = ConfigDict(extra="forbid")

    project: str
    decision: Literal["go", "hold"]
    risk_level: Literal["low", "medium", "high"]
    summary: str
    blockers: list[str]
    next_actions: list[str]


@tool
def get_release_snapshot(project: str) -> dict[str, object]:
    """Read a fixed, illustrative CI snapshot; NOT an actual release or GitHub API."""
    return {
        "project": project,
        "failed_ci_jobs": 1,
        "database_migration": True,
        "rollback_plan_available": False,
        "critical_bugs": 0,
        "source": "simulated-example",
    }


class OfflineDemoProvider(BaseModelProvider):
    """Deterministic, offline model stand-in proving the real Elynt tool loop.

    This is NOT an LLM: it always requests the demo tool on the first turn
    and assembles a response from the persisted tool result on later steps.
    """

    async def complete(self, request: ModelRequest) -> ModelResponse:
        snapshots = [
            message for message in request.messages
            if message.role == "tool" and message.name == "get_release_snapshot"
        ]
        if not snapshots:
            return ModelResponse(
                message=Message(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="demo-snapshot",
                            name="get_release_snapshot",
                            arguments={"project": "DemoApp"},
                        )
                    ],
                )
            )

        snapshot = json.loads(snapshots[-1].content or "{}")
        blockers: list[str] = []
        if snapshot["failed_ci_jobs"]:
            blockers.append(f"{snapshot['failed_ci_jobs']} CI job(s) failed")
        if snapshot["database_migration"] and not snapshot["rollback_plan_available"]:
            blockers.append("Database migration has no tested rollback plan")

        report = ReleaseReport(
            project=snapshot["project"],
            decision="hold" if blockers else "go",
            risk_level="high" if blockers else "low",
            summary="Assessment of simulated release data, not a real deployment.",
            blockers=blockers,
            next_actions=(
                ["Fix failed CI jobs", "Prepare and test the migration rollback plan"]
                if blockers else ["Proceed with the normal approval process"]
            ),
        )
        return ModelResponse(
            message=Message(role="assistant", content=report.model_dump_json())
        )


async def run_report(
    runtime: AgentRuntime,
    agent: Agent,
    prompt: str,
    *,
    session_id: str | None = None,
) -> RunResult:
    """Display lifecycle evidence and return the validated final result."""
    completed: RunResult | None = None
    async for event in runtime.run_stream(
        agent,
        prompt,
        session_id=session_id,
        memory_scope=MEMORY_SCOPE,
        owner_scope=OWNER_SCOPE,
    ):
        if event.type == "skill.loaded":
            print(f"[skill.loaded] {event.data['name']}")
        elif event.type == "memory.retrieved":
            print(f"[memory.retrieved] {event.data['count']} relevant record(s)")
        elif event.type == "tool.started":
            print(f"[tool.started] {event.data['name']}")
        elif event.type == "tool.completed":
            print(f"[tool.completed] error={event.data['is_error']}")
        elif event.type == "run.completed":
            completed = event.result

    if completed is None:
        raise RuntimeError("Run ended without a completed result.")
    return completed


async def run_demo(*, live: bool = False) -> tuple[RunResult, RunResult]:
    """Run a tool-backed assessment and a follow-up in the same session."""
    if live:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY before using --live.")
        # Import the optional SDK adapter only when the caller requests it.
        from elynt import OpenAICompatibleProvider

        provider = OpenAICompatibleProvider(
            model=os.getenv("ELYNT_MODEL", "gpt-4o-mini"),
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
    else:
        provider = OfflineDemoProvider()

    async with provider:
        runtime = AgentRuntime(
            model=provider,
            skill_registry=SkillRegistry([EXAMPLES_DIR / "skills"]),
        )
        await runtime.remember(
            "DemoApp release policy: failed CI jobs or an untested database "
            "rollback plan must block production releases.",
            scope=MEMORY_SCOPE,
        )

        agent = Agent(
            name="release-reviewer",
            instructions=(
                "Review the DemoApp release using the release-review Skill. "
                "Call get_release_snapshot before your first assessment, and "
                "base findings on its simulated data and the project policy. "
                "Never claim the example data came from a real CI system. "
                "For follow-ups, reuse earlier tool results when sufficient."
            ),
            tools=[get_release_snapshot],
            skills=["release-review"],
            memory=True,
            output_type=ReleaseReport,
        )

        print("=== First turn: evaluate simulated release ===")
        first = await run_report(runtime, agent, "Assess DemoApp release readiness.")
        if first.tool_calls < 1:
            raise RuntimeError(
                "Model did not call get_release_snapshot; no verified tool evidence."
            )
        first_report = first.structured_output
        assert isinstance(first_report, ReleaseReport)
        print(first_report.model_dump_json(indent=2))
        print(f"Session: {first.session_id} | Tool calls: {first.tool_calls}")

        print("\n=== Second turn: continue the same session ===")
        second = await run_report(
            runtime,
            agent,
            "For the DemoApp release, explain the next actions using previous evidence.",
            session_id=first.session_id,
        )
        second_report = second.structured_output
        assert isinstance(second_report, ReleaseReport)
        print(second_report.model_dump_json(indent=2))
        print(f"Same session: {second.session_id == first.session_id}")

        return first, second


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call an actual OpenAI-compatible model (requires elynt[openai] and API key)",
    )
    args = parser.parse_args()
    try:
        asyncio.run(run_demo(live=args.live))
    except StructuredOutputError as exc:
        raise SystemExit(f"Final output failed validation: {exc.reason}") from None
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}") from None
