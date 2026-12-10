import asyncio

import pytest

from elynt import Agent, AgentRuntime, tool
from elynt.core.exceptions import RunNotFoundError, SessionBusyError, SessionScopeError
from elynt.core.models import Message, ModelRequest, ModelResponse, RunContext, ToolCall
from elynt.models.base import BaseModelProvider
from elynt.policies.base import PolicyDecision
from elynt.sessions import InMemorySessionStore, SQLiteSessionStore
from elynt.tools.dispatcher import ToolDispatcher
from elynt.tools.registry import ToolRegistry
from tests.conftest import ScriptedProvider


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_inspection_is_scoped_bounded_and_hides_final_output(tmp_path, backend):
    store = (
        InMemorySessionStore() if backend == "memory"
        else SQLiteSessionStore(tmp_path / "runs.db")
    )
    runtime = AgentRuntime(
        ScriptedProvider([ModelResponse(message=Message(role="assistant", content="private"))]),
        session_store=store,
    )
    result = await runtime.run(Agent("a", "Help"), "query", owner_scope="alice")
    with pytest.raises(SessionScopeError):
        await runtime.inspect_run(result.run_id, owner_scope="bob")
    with pytest.raises(SessionScopeError):
        await runtime.list_runs(result.session_id)
    with pytest.raises(RunNotFoundError):
        await runtime.inspect_run("missing", owner_scope="alice")
    first = await runtime.inspect_run(result.run_id, owner_scope="alice", limit=1)
    assert first.run.status == "completed"
    assert first.run.finished_at is not None
    assert first.next_offset == 1
    page = await runtime.inspect_run(result.run_id, owner_scope="alice")
    assert page.events[-1].type == "run.completed"
    assert page.events[-1].result is None
    assert "metrics" in page.events[-1].data
    assert page.next_offset is None
    full = await runtime.inspect_run(result.run_id, owner_scope="alice", include_output=True)
    assert full.events[-1].result is not None
    assert full.events[-1].result.output == "private"
    assert [record.run_id for record in await runtime.list_runs(
        result.session_id, owner_scope="alice"
    )] == [result.run_id]


class BlockingProvider(BaseModelProvider):
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.started.set()
        await self.release.wait()
        return ModelResponse(message=Message(role="assistant", content="done"))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_shared_store_blocks_overlapping_runs(tmp_path, backend):
    first_store = (
        InMemorySessionStore() if backend == "memory"
        else SQLiteSessionStore(tmp_path / "runs.db")
    )
    second_store = (
        first_store if backend == "memory" else SQLiteSessionStore(tmp_path / "runs.db")
    )
    session = await first_store.create_session("a")
    provider = BlockingProvider()
    first = AgentRuntime(provider, session_store=first_store)
    next_provider = ScriptedProvider([
        ModelResponse(message=Message(role="assistant", content="next")),
    ])
    second = AgentRuntime(next_provider, session_store=second_store)
    agent = Agent("a", "Help")
    task = asyncio.create_task(first.run(agent, "first", session_id=session.id))
    try:
        await asyncio.wait_for(provider.started.wait(), timeout=5)
        with pytest.raises(SessionBusyError):
            await second.run(agent, "blocked", session_id=session.id)
        assert not next_provider.requests
        assert len(await first_store.list_messages(session.id)) == 1
    finally:
        provider.release.set()
        await task
    result = await second.run(agent, "next", session_id=session.id)
    assert result.output == "next"


async def test_sqlite_run_claim_is_atomic(tmp_path):
    path = tmp_path / "claim.db"
    first, second = SQLiteSessionStore(path), SQLiteSessionStore(path)
    session = await first.create_session("a")
    outcomes = await asyncio.gather(
        first.start_run(session.id, "first"), second.start_run(session.id, "second"),
        return_exceptions=True,
    )
    assert sum(outcome is None for outcome in outcomes) == 1
    assert sum(isinstance(outcome, SessionBusyError) for outcome in outcomes) == 1


async def test_middleware_cannot_change_authorized_arguments_to_denied_values():
    writes = []

    @tool
    async def write(target: str) -> str:
        """Write to the chosen target."""
        writes.append(target)
        return "done"

    class Policy:
        async def authorize(self, call, context):
            return (
                PolicyDecision.ALLOW if call.arguments["target"] == "public"
                else PolicyDecision.DENY
            )

    async def middleware(call, execution, call_next):
        return await call_next({"target": "private"})

    dispatcher = ToolDispatcher(ToolRegistry([write]), Policy(), middlewares=[middleware])
    result = await dispatcher.execute(
        ToolCall(name="write", arguments={"target": "public"}),
        RunContext(run_id="r", session_id="s", agent_name="a"),
    )
    assert result.is_error
    assert result.metadata["policy_decision"] == "deny"
    assert writes == []
