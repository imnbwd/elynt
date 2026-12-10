"""Deterministic offline runtime scenarios; python -m benchmarks.run."""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from statistics import median
from time import perf_counter

from elynt import Agent, AgentRuntime, RuntimeConfig, tool
from elynt.core.models import Message, ModelRequest, ModelResponse, RunResult, ToolCall, Usage
from elynt.models.base import BaseModelProvider
from elynt.runtime import BudgetProgress, ContextLimits, ExecutionBudget
from elynt.runtime.context import HeuristicTokenEstimator
from elynt.sessions.base import InMemorySessionStore

Respond = Callable[[ModelRequest], Message]


class BenchmarkProvider(BaseModelProvider):
    def __init__(self, responders: list[Respond]) -> None:
        self.responders = list(responders)
        self.requests: list[ModelRequest] = []
        self.estimator = HeuristicTokenEstimator()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        estimated = self.estimator.estimate(request.messages, request.tools)
        message = self.responders.pop(0)(request)
        completion = self.estimator.estimate([message], [])
        return ModelResponse(
            message=message,
            usage=Usage(
                prompt_tokens=estimated,
                completion_tokens=completion,
                total_tokens=estimated + completion,
            ),
        )


def call(name: str, **arguments: object) -> Message:
    return Message(role="assistant", tool_calls=[ToolCall(name=name, arguments=arguments)])


def answer(text: str) -> Message:
    return Message(role="assistant", content=text)


def last_tool(request: ModelRequest) -> str:
    last = request.messages[-1]
    if last.role != "tool":
        raise AssertionError("Expected a real tool response.")
    return last.content or ""


def make_tool(index: int):
    @tool(name=f"lookup_{index}", description=f"Lookup record number {index}.")
    def lookup() -> str:
        return str(index)

    return lookup


def report(
    scenario: str, variant: str, result: RunResult | BudgetProgress, success: bool,
) -> dict:
    m = result.metrics
    return {
        "scenario": scenario,
        "variant": variant,
        "success": success,
        "estimated_tokens": m.model_usage.total_tokens + m.summary_usage.total_tokens,
        "model_calls": m.model_calls,
        "tool_calls": m.tool_calls,
        "tool_errors": m.tool_errors,
        "elapsed_ms": m.duration_ms,
    }


async def tool_selection(dynamic: bool) -> dict:
    def select(request: ModelRequest) -> Message:
        assert any(d.name == "lookup_0" for d in request.tools)
        return call("lookup_0")

    provider = BenchmarkProvider([select, lambda req: answer(last_tool(req))])
    runtime = AgentRuntime(provider, config=RuntimeConfig(report_context=True))
    result = await runtime.run(
        Agent("benchmark", "Use lookup_0.", tools=[make_tool(i) for i in range(100)],
              dynamic_tools=dynamic),
        "lookup_0",
    )
    return report("tool_selection", "dynamic" if dynamic else "static", result,
                  result.output == "0" and result.metrics.tool_errors == 0)


async def long_history(capped: bool) -> dict:
    store = InMemorySessionStore()
    session = await store.create_session("history")
    for i in range(8):
        await store.append_message(session.id, Message(role="user", content=f"Old {i}"))
        await store.append_message(
            session.id, Message(role="assistant", content="historical detail " * 100)
        )
    provider = BenchmarkProvider([lambda req: answer(req.messages[-1].content or "")])
    runtime = AgentRuntime(
        provider, session_store=store,
        config=RuntimeConfig(
            max_history_messages=100,
            context_limits=ContextLimits(history_tokens=300) if capped else None,
        ),
    )
    result = await runtime.run(Agent("history", "Repeat the current message."), "current",
                               session_id=session.id)
    intact = len(await store.list_messages(session.id)) == 18
    return report("long_history", "capped" if capped else "uncapped", result,
                  result.output == "current" and intact)


async def artifact_read() -> dict:
    payload = "prefix:" + "x" * 1000 + ":tail"

    @tool
    def large() -> str:
        """Return a large document."""
        return payload

    def read(req: ModelRequest) -> Message:
        match = re.search(r"Artifact ([0-9a-f]{32});", last_tool(req))
        if match is None:
            raise AssertionError("Artifact reference missing.")
        return call("elynt_read_artifact", artifact_id=match.group(1), offset=1007)

    provider = BenchmarkProvider([
        lambda req: call("large"), read, lambda req: answer(last_tool(req)),
    ])
    result = await AgentRuntime(
        provider, config=RuntimeConfig(artifact_max_chars=5000, max_tool_output_chars=128)
    ).run(Agent("artifact", "Read the tail.", tools=[large]), "Read the tail")
    return report("artifact_read", "paged", result,
                  result.output.endswith(":tail") and result.metrics.tool_errors == 0)


async def budget_stop() -> dict:
    provider = BenchmarkProvider([lambda req: call("lookup_0")])
    runtime = AgentRuntime(provider)
    outcome = await runtime.run_outcome(
        Agent("budget", "Lookup then answer.", tools=[make_tool(0)]), "lookup_0",
        budget=ExecutionBudget(max_model_calls=1),
    )
    stopped = (
        isinstance(outcome, BudgetProgress)
        and outcome.reason == "model_calls"
        and len(provider.requests) == 1
    )
    return report("budget_stop", "one_attempt", outcome, stopped)


async def tool_failure() -> dict:
    @tool
    def fail() -> str:
        """A deliberately failing tool."""
        raise RuntimeError("private diagnostic")

    def recover(req: ModelRequest) -> Message:
        value = last_tool(req)
        return answer("recovered" if "unknown" in value and "private diagnostic" not in value
                      else "unsafe")

    provider = BenchmarkProvider([lambda req: call("fail"), recover])
    result = await AgentRuntime(provider).run(
        Agent("failure", "Recover safely.", tools=[fail]), "try"
    )
    return report("tool_failure", "unknown_outcome", result,
                  result.output == "recovered" and result.metrics.tool_errors == 1)


async def run_suite(repeats: int = 3) -> list[dict]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    cases: list[Callable[[], Awaitable[dict]]] = [
        lambda: tool_selection(False), lambda: tool_selection(True),
        lambda: long_history(False), lambda: long_history(True),
        artifact_read, budget_stop, tool_failure,
    ]
    reports = []
    for case in cases:
        samples = [await case() for _ in range(repeats)]
        result = dict(samples[0])
        result["success"] = all(sample["success"] for sample in samples)
        result["elapsed_ms"] = median(sample["elapsed_ms"] for sample in samples)
        result["repeats"] = repeats
        reports.append(result)
    return reports


async def main() -> None:
    started = perf_counter()
    reports = await run_suite()
    print(json.dumps({
        "mode": "offline_synthetic",
        "suite_elapsed_ms": (perf_counter() - started) * 1000,
        "results": reports,
    }, indent=2))
    if not all(item["success"] for item in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
