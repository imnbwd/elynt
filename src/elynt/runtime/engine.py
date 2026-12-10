from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from elynt.core.agent import Agent
from elynt.core.models import Memory, RunEvent, RunInspection, RunRecord, RunResult
from elynt.memory.base import InMemoryMemoryStore, MemoryStore
from elynt.models.base import ModelProvider
from elynt.observability.pricing import CostCalculator
from elynt.policies import AllowAllPolicy, ExecutionPolicy
from elynt.runtime.artifacts import ArtifactStoreFactory, memory_artifact_store
from elynt.runtime.budget import BudgetExceededError, BudgetProgress, ExecutionBudget
from elynt.runtime.config import RuntimeConfig
from elynt.runtime.context import ContextBuilder, TokenEstimator
from elynt.runtime.events import EventBus, HookRegistry
from elynt.runtime.run_executor import RunExecutor
from elynt.runtime.summarization import ContextCompactor, ContextSummarizer
from elynt.sessions.base import InMemorySessionStore, SessionStore
from elynt.sessions.inspection import RunInspector
from elynt.sessions.summary import InMemorySummaryStore, SummaryStore
from elynt.skills.base import SkillSource
from elynt.tools.middleware import ToolMiddleware


class AgentRuntime:
    """Public runtime facade and composition root for Agent execution.

    Composition dependencies are fixed at construction to prevent facade and
    executor from silently using different stores or providers.
    """

    _COMPOSED_DEPENDENCIES = frozenset({
        "model", "session_store", "memory_store", "skill_registry", "policy",
        "event_bus", "hooks", "config", "cost_calculator", "context_builder",
        "tool_middlewares", "artifact_store_factory",
    })

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in self._COMPOSED_DEPENDENCIES
            and getattr(self, "_composition_locked", False)
        ):
            raise AttributeError(
                f"AgentRuntime.{name} is fixed after construction; "
                "create a new runtime to replace dependencies."
            )
        super().__setattr__(name, value)

    def __init__(
        self,
        model: ModelProvider,
        *,
        session_store: SessionStore | None = None,
        memory_store: MemoryStore | None = None,
        skill_registry: SkillSource | None = None,
        policy: ExecutionPolicy | None = None,
        event_bus: EventBus | None = None,
        hooks: HookRegistry | None = None,
        config: RuntimeConfig | None = None,
        token_estimator: TokenEstimator | None = None,
        summarizer: ContextSummarizer | None = None,
        summary_store: SummaryStore | None = None,
        cost_calculator: CostCalculator | None = None,
        tool_middlewares: Sequence[ToolMiddleware] = (),
        context_builder: ContextBuilder | None = None,
        artifact_store_factory: ArtifactStoreFactory = memory_artifact_store,
    ) -> None:
        self.tool_middlewares = tuple(tool_middlewares)
        self.artifact_store_factory = artifact_store_factory
        self.model = model
        self.session_store = (
            session_store if session_store is not None else InMemorySessionStore()
        )
        self.memory_store = (
            memory_store if memory_store is not None else InMemoryMemoryStore()
        )
        self.skill_registry = skill_registry
        self.policy = policy if policy is not None else AllowAllPolicy()
        self.event_bus = event_bus if event_bus is not None else EventBus()
        self.hooks = hooks if hooks is not None else HookRegistry()
        self.config = config if config is not None else RuntimeConfig()
        self.cost_calculator = cost_calculator
        if context_builder is not None and token_estimator is not None:
            raise ValueError("Supply a context builder or token estimator, not both.")
        self.context_builder = context_builder if context_builder is not None else ContextBuilder(
            self.config.max_history_messages, estimator=token_estimator,
            memory_limit=self.config.memory_limit,
            memory_token_budget=self.config.memory_token_budget,
        )
        if summarizer is not None and self.config.max_context_tokens is None:
            raise ValueError("Context summarization requires max_context_tokens.")
        self.compactor = (
            ContextCompactor(
                summarizer,
                summary_store if summary_store is not None else InMemorySummaryStore(),
                self.context_builder.estimator,
                keep_last_turns=self.config.summary_keep_last_turns,
                max_batch_tokens=self.config.summary_max_batch_tokens,
                max_summary_chars=self.config.summary_max_chars,
            )
            if summarizer is not None
            else None
        )
        self._active_sessions: set[str] = set()
        self._executor = RunExecutor(
            self.model,
            session_store=self.session_store,
            memory_store=self.memory_store,
            skill_registry=self.skill_registry,
            policy=self.policy,
            config=self.config,
            context_builder=self.context_builder,
            compactor=self.compactor,
            cost_calculator=self.cost_calculator,
            tool_middlewares=self.tool_middlewares,
            artifact_store_factory=self.artifact_store_factory,
            emit=self._emit,
            active_sessions=self._active_sessions,
        )
        self._composition_locked = True

    @property
    def compactor(self) -> ContextCompactor | None:
        """Expose the configured compactor and keep the executor in sync."""
        return self._compactor

    @compactor.setter
    def compactor(self, value: ContextCompactor | None) -> None:
        if getattr(self, "_active_sessions", None):
            raise RuntimeError("Cannot replace a compactor while a run is active.")
        self._compactor = value
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.compactor = value

    async def run(
        self,
        agent: Agent,
        message: str,
        *,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        memory_scope: str | None = None,
        owner_scope: str | None = None,
        budget: ExecutionBudget | None = None,
    ) -> RunResult:
        result: RunResult | None = None
        async for event in self.run_stream(
            agent,
            message,
            session_id=session_id,
            metadata=metadata,
            memory_scope=memory_scope,
            owner_scope=owner_scope,
            budget=budget,
        ):
            if event.type == "run.completed":
                result = event.result
        if result is None:
            raise RuntimeError("Agent run ended without a completed result.")
        return result

    async def run_outcome(
        self,
        agent: Agent,
        message: str,
        *,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        memory_scope: str | None = None,
        owner_scope: str | None = None,
        budget: ExecutionBudget | None = None,
    ) -> RunResult | BudgetProgress:
        """Return an explicit incomplete outcome only for budget exhaustion.

        Other failures and cancellations propagate. This does not generate
        additional model calls or claim that an incomplete answer is verified.
        """
        try:
            return await self.run(
                agent, message, session_id=session_id, metadata=metadata,
                memory_scope=memory_scope, owner_scope=owner_scope, budget=budget,
            )
        except BudgetExceededError as exc:
            if exc.progress is None:
                raise
            return exc.progress

    async def run_stream(
        self,
        agent: Agent,
        message: str,
        *,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        memory_scope: str | None = None,
        owner_scope: str | None = None,
        budget: ExecutionBudget | None = None,
    ) -> AsyncIterator[RunEvent]:
        """Stream events produced by the dedicated RunExecutor."""
        stream = self._executor.run_stream(
            agent,
            message,
            session_id=session_id,
            metadata=metadata,
            memory_scope=memory_scope,
            owner_scope=owner_scope,
            budget=budget,
        )
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()

    async def inspect_run(
        self,
        run_id: str,
        *,
        owner_scope: str | None = None,
        memory_scope: str | None = None,
        offset: int = 0,
        limit: int = 100,
        include_output: bool = False,
    ) -> RunInspection:
        """Read a bounded event page with scope checks; never execute anything."""
        return await RunInspector(self.session_store).inspect(
            run_id, owner_scope=owner_scope, memory_scope=memory_scope,
            offset=offset, limit=limit, include_output=include_output,
        )

    async def list_runs(
        self,
        session_id: str,
        *,
        owner_scope: str | None = None,
        memory_scope: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> list[RunRecord]:
        """List recent runs for an authorized session, newest first."""
        return await RunInspector(self.session_store).list_runs(
            session_id, owner_scope=owner_scope, memory_scope=memory_scope,
            offset=offset, limit=limit,
        )

    async def recover_session_tools(
        self,
        session_id: str,
        *,
        owner_scope: str | None = None,
        memory_scope: str | None = None,
    ) -> int:
        """Delegate explicit interrupted-tool recovery to the run executor."""
        return await self._executor.recover_session_tools(
            session_id,
            owner_scope=owner_scope,
            memory_scope=memory_scope,
        )

    async def _emit(
        self,
        run_id: str,
        event_type: str,
        data: dict[str, Any] | None = None,
        result: RunResult | None = None,
    ) -> RunEvent:
        event = RunEvent(
            type=event_type,
            run_id=run_id,
            data=data or {},
            result=result,
        )
        # Token deltas are transient; the assembled assistant message is persisted.
        if event_type != "text_delta":
            await self.session_store.append_event(event)
        await self.event_bus.publish(event)
        await self.hooks.dispatch(event)
        return event

    async def remember(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        *,
        scope: str,
    ) -> str:
        if not content.strip():
            raise ValueError("Memory content must not be empty.")
        if not scope.strip():
            raise ValueError("Memory scope must not be empty.")
        memory = Memory(content=content, scope=scope, metadata=metadata or {})
        await self.memory_store.save(memory)
        return memory.id
