"""Coordinates one Agent run and its session lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Sequence
from contextlib import ExitStack
from decimal import Decimal
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from pydantic import ValidationError

from elynt.core.agent import Agent
from elynt.core.exceptions import (
    ProviderError,
    RuntimeLimitError,
    RunTimeoutError,
    SessionBusyError,
    SessionNotFoundError,
    SessionRecoveryRequiredError,
    SessionScopeError,
    StructuredOutputError,
)
from elynt.core.models import (
    Message,
    ModelRequest,
    RunContext,
    RunEvent,
    RunResult,
    Session,
    ToolCall,
    ToolResult,
    Usage,
)
from elynt.core.verification import OutcomeVerificationError
from elynt.memory.base import MemoryStore
from elynt.models.base import ModelProvider
from elynt.observability.metrics import RunMeter
from elynt.observability.pricing import CostCalculator
from elynt.policies import ExecutionPolicy
from elynt.runtime.artifacts import (
    ArtifactMiddleware,
    ArtifactStoreFactory,
    memory_artifact_store,
)
from elynt.runtime.budget import (
    BudgetController,
    BudgetExceededError,
    BudgetProgress,
    ExecutionBudget,
)
from elynt.runtime.capabilities import build_registry
from elynt.runtime.config import RuntimeConfig
from elynt.runtime.context import ContextBuilder
from elynt.runtime.model_executor import ModelExecutionResult, ModelExecutor
from elynt.runtime.streaming import isolate_stream
from elynt.runtime.summarization import (
    ContextCompactor,
    SummaryObservation,
    summary_message,
)
from elynt.runtime.tool_history import inspect_tool_history
from elynt.runtime.tool_lifecycle import ToolLifecycle
from elynt.sessions.base import AbandonedRunRecovery, SessionStore
from elynt.skills.base import SkillSource
from elynt.tools.dispatcher import ToolDispatcher
from elynt.tools.middleware import ToolMiddleware


class EventEmitter(Protocol):
    """Runtime-owned event publication callback."""

    def __call__(
        self,
        run_id: str,
        event_type: str,
        data: dict[str, Any] | None = None,
        result: RunResult | None = None,
    ) -> Awaitable[RunEvent]: ...


class RunExecutor:
    """Execute Agent turns using dependencies composed by AgentRuntime.

    This component owns the run loop, session execution lock, timeout and
    cancellation settlement, and explicit recovery. It does not construct
    application dependencies or publish events directly.
    """

    def __init__(
        self,
        model: ModelProvider,
        *,
        session_store: SessionStore,
        memory_store: MemoryStore,
        skill_registry: SkillSource | None,
        policy: ExecutionPolicy,
        config: RuntimeConfig,
        context_builder: ContextBuilder,
        compactor: ContextCompactor | None,
        cost_calculator: CostCalculator | None,
        tool_middlewares: Sequence[ToolMiddleware] = (),
        artifact_store_factory: ArtifactStoreFactory = memory_artifact_store,
        emit: EventEmitter,
        active_sessions: set[str] | None = None,
    ) -> None:
        self.model = model
        self.session_store = session_store
        self.memory_store = memory_store
        self.skill_registry = skill_registry
        self.policy = policy
        self.config = config
        self.context_builder = context_builder
        self.compactor = compactor
        self.cost_calculator = cost_calculator
        self.tool_middlewares = tuple(tool_middlewares)
        self.artifact_store_factory = artifact_store_factory
        self._emit = emit
        self._active_sessions = active_sessions if active_sessions is not None else set()
        self._tool_lifecycle = ToolLifecycle(self.session_store, self._emit)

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
    ) -> AsyncGenerator[RunEvent, None]:
        """Stream events while isolating consumer processing from the run timeout."""
        source = self._run_stream_events(
            agent,
            message,
            session_id=session_id,
            metadata=metadata,
            memory_scope=memory_scope,
            owner_scope=owner_scope,
            budget=budget,
        )
        stream = isolate_stream(
            source, max_queue_size=self.config.stream_buffer_size
        )
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()

    async def _resolve_session(
        self,
        agent: Agent,
        *,
        session_id: str | None,
        metadata: dict[str, Any] | None,
        owner_scope: str | None,
        memory_scope: str | None,
    ) -> Session:
        """Resolve a session and verify caller-provided trusted scope bindings."""
        session = await self.session_store.get_session(session_id) if session_id else None
        if session_id and session is None:
            raise SessionNotFoundError(f"Session '{session_id}' does not exist.")
        if session is not None:
            if session.agent_name != agent.name:
                raise SessionScopeError(
                    f"Session belongs to agent '{session.agent_name}', not '{agent.name}'."
                )
            # Legacy unscoped sessions cannot be upgraded silently.
            if session.owner_scope != owner_scope:
                raise SessionScopeError("Session owner scope does not match.")
            if session.memory_scope != memory_scope:
                raise SessionScopeError("Session memory scope does not match.")
            return session

        kwargs: dict[str, Any] = {"metadata": metadata, "session_id": session_id}
        # Keep legacy custom SessionStore compatibility for unscoped runs.
        if owner_scope is not None:
            kwargs["owner_scope"] = owner_scope
        if memory_scope is not None:
            kwargs["memory_scope"] = memory_scope
        session = await self.session_store.create_session(agent.name, **kwargs)
        if session.owner_scope != owner_scope or session.memory_scope != memory_scope:
            raise SessionScopeError("Session store did not preserve requested scopes.")
        return session

    async def _start_session_run(self, session: Session, run_id: str) -> None:
        """Claim the session before reading history, avoiding cross-runtime races."""
        await self.session_store.start_run(session.id, run_id)
        try:
            history_state = inspect_tool_history(
                await self.session_store.list_messages(session.id)
            )
            if not history_state.is_valid or history_state.outstanding:
                raise SessionRecoveryRequiredError(
                    "Session contains interrupted or malformed tool history. "
                    "Call recover_session_tools after confirming the prior run stopped."
                )
        except Exception as exc:
            await self.session_store.finish_run(run_id, "failed", type(exc).__name__)
            raise

    async def _run_stream_events(
        self,
        agent: Agent,
        message: str,
        *,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        memory_scope: str | None = None,
        owner_scope: str | None = None,
        budget: ExecutionBudget | None = None,
    ) -> AsyncGenerator[RunEvent, None]:
        """Execute and persist one run; public streaming is handled by isolate_stream."""
        if not message.strip():
            raise ValueError("User message must not be empty.")
        # The application must supply trusted, authenticated scope values.
        if owner_scope is not None and not owner_scope.strip():
            raise ValueError("owner_scope must not be blank.")
        if memory_scope is not None and not memory_scope.strip():
            raise ValueError("memory_scope must not be blank.")
        if agent.memory and memory_scope is None:
            raise ValueError("Memory-enabled runs require an explicit memory_scope.")

        effective_budget = (self.config.budget or ExecutionBudget()).restrict(budget)
        budgeted_model = any(v is not None for v in (
            effective_budget.max_total_tokens, effective_budget.max_cost_usd,
            effective_budget.max_model_calls,
        ))
        run_id = str(uuid4())
        deadline = asyncio.get_running_loop().time() + self.config.timeout
        session: Session | None = None
        acquired = False
        try:
            # Retain one deadline for preparation and the execution loop.
            async with asyncio.timeout_at(deadline):
                session = await self._resolve_session(
                    agent,
                    session_id=session_id,
                    metadata=metadata,
                    owner_scope=owner_scope,
                    memory_scope=memory_scope,
                )
                if session.id in self._active_sessions:
                    raise SessionBusyError(f"Session '{session.id}' already has an active run.")
                self._active_sessions.add(session.id)
                acquired = True
                await self._start_session_run(session, run_id)
        except BaseException as exc:
            if acquired and session is not None:
                self._active_sessions.discard(session.id)
                if isinstance(exc, (TimeoutError, asyncio.CancelledError)):
                    # start_run may have committed just before interruption.
                    await self.session_store.finish_run(
                        run_id,
                        "failed" if isinstance(exc, TimeoutError) else "cancelled",
                        "Run timed out." if isinstance(exc, TimeoutError) else "Run cancelled.",
                    )
            if isinstance(exc, TimeoutError):
                raise RunTimeoutError("Agent run exceeded its configured timeout.") from exc
            raise

        resources = ExitStack()
        try:
            pending_tool_calls: dict[str, ToolCall] = {}
            started_tool_ids: set[str] = set()
            finalized = False
            meter = RunMeter(self.cost_calculator)
            controller = BudgetController(
                effective_budget, meter, self.context_builder.estimator
            ) if budgeted_model else None
            tool_limit = min(
                self.config.max_tool_calls,
                effective_budget.max_tool_calls or self.config.max_tool_calls,
            )
            model_executor = ModelExecutor(
                self.model,
                meter,
                max_attempts=self.config.max_model_attempts,
                retry_initial_delay=self.config.retry_initial_delay,
                retry_max_delay=self.config.retry_max_delay,
                budget=controller,
            )

            async def emit_model_event(
                event_type: str, data: dict[str, Any]
            ) -> RunEvent:
                return await self._emit(run_id, event_type, data)

            try:
                timeout_scope = asyncio.timeout_at(deadline)
                async with timeout_scope:
                    yield await self._emit(run_id, "run.started", {"session_id": session.id})
                    await self.session_store.append_message(
                        session.id,
                        Message(role="user", content=message),
                    )
                    history = await self.session_store.list_messages(session.id)
                    checkpoint = (
                        await self.compactor.store.get(session.id)
                        if self.compactor is not None
                        else None
                    )
                    # A checkpoint is only usable for an append-only history.
                    if checkpoint is not None:
                        if checkpoint.owner_scope != session.owner_scope:
                            # A summary must not cross the session's identity boundary.
                            checkpoint = None
                        elif checkpoint.covered_messages >= len(history):
                            checkpoint = None
                    remaining_history = (
                        history[checkpoint.covered_messages:]
                        if checkpoint is not None
                        else history
                    )
                    context_messages, loaded_skills, memories_used = (
                        await self.context_builder.build(
                            agent,
                            remaining_history,
                            message,
                            self.skill_registry,
                            self.memory_store,
                            memory_scope=memory_scope,
                            trim_history=self.compactor is None,
                        )
                    )
                    fixed_prefix_size = (
                        len(context_messages) - len(remaining_history)
                        if self.compactor is not None else 1 + int(bool(memories_used))
                    )
                    if checkpoint is not None:
                        context_messages.insert(
                            fixed_prefix_size, summary_message(checkpoint.summary)
                        )
                    for skill_name in loaded_skills:
                        yield await self._emit(run_id, "skill.loaded", {"name": skill_name})
                    if memories_used:
                        yield await self._emit(run_id, "memory.retrieved", {"count": memories_used})
    
                    registry = build_registry(
                        agent, message, self.skill_registry,
                        artifacts_enabled=bool(self.config.artifact_max_chars),
                    )
                    middlewares = self.tool_middlewares
                    if self.config.artifact_max_chars:
                        artifacts = ArtifactMiddleware(
                            resources.enter_context(
                                self.artifact_store_factory(self.config.artifact_max_chars)
                            ),
                            self.config.max_tool_output_chars,
                        )
                        artifacts.register_reader(registry)
                        middlewares = (artifacts, *middlewares)
                    dispatcher = ToolDispatcher(
                        registry,
                        self.policy,
                        timeout=self.config.tool_timeout,
                        max_output_chars=self.config.max_tool_output_chars,
                        middlewares=middlewares,
                    )
                    tool_context = RunContext(
                        run_id=run_id,
                        session_id=session.id,
                        agent_name=agent.name,
                        metadata=metadata or {},
                    )
                    total_tool_calls = 0
                    total_usage = Usage()
    
                    for step in range(1, self.config.max_steps + 1):
                        request_messages = context_messages
                        dropped = 0
                        input_budget: int | None = None
                        if self.config.max_context_tokens is not None:
                            reserve = self.config.max_tokens or self.config.reserved_output_tokens
                            input_budget = self.config.max_context_tokens - reserve
                            if self.compactor is not None and (
                                controller is None or isinstance(self.compactor, ContextCompactor)
                            ):
                                trigger = max(1, int(
                                    input_budget * self.config.summary_trigger_ratio
                                ))
                                if self.context_builder.estimator.estimate(
                                    context_messages, registry.definitions
                                ) > trigger:
                                    observations: list[
                                        tuple[SummaryObservation, Decimal | None]
                                    ] = []

                                    def record_summary_call(
                                        observation: SummaryObservation,
                                        *,
                                        _meter: RunMeter = meter,
                                        _observations: list[
                                            tuple[SummaryObservation, Decimal | None]
                                        ] = observations,
                                    ) -> None:
                                        amount = _meter.summary_call(
                                            observation.model,
                                            observation.usage,
                                            success=observation.success,
                                        )
                                        _observations.append((observation, amount))

                                    summary_error: Exception | None = None
                                    compacted = None
                                    try:
                                        extra: dict[str, Any] = (
                                            {"prepare_request": controller.prepare_summary}
                                            if controller is not None else {}
                                        )
                                        compacted = await self.compactor.compact(
                                            context_messages,
                                            prefix_size=fixed_prefix_size,
                                            checkpoint=checkpoint,
                                            session_id=session.id,
                                            owner_scope=session.owner_scope,
                                            tools=registry.definitions,
                                            target_input_tokens=trigger,
                                            on_summary_call=record_summary_call,
                                            **extra,
                                        )
                                    except Exception as exc:
                                        summary_error = exc
                                    # Emit each summary call even if a later batch fails.
                                    for observation, amount in observations:
                                        yield await self._emit(
                                            run_id,
                                            "summary.model_called",
                                            {
                                                "step": step,
                                                "model": observation.model,
                                                "duration_ms": observation.duration_ms,
                                                "success": observation.success,
                                                "usage": (
                                                    observation.usage.model_dump()
                                                    if observation.usage else None
                                                ),
                                                "cost_usd": (
                                                    str(amount) if amount is not None else None
                                                ),
                                            },
                                        )
                                    if summary_error is not None:
                                        # Fall back to ordinary context trimming.
                                        yield await self._emit(
                                            run_id,
                                            "context.summary_failed",
                                            {
                                                "step": step,
                                                "error_type": type(summary_error).__name__,
                                            },
                                        )
                                    elif compacted is not None:
                                        context_messages = compacted.messages
                                        checkpoint = compacted.checkpoint
                                        if compacted.summarized_messages:
                                            yield await self._emit(
                                                run_id,
                                                "context.summarized",
                                                {
                                                    "step": step,
                                                    "summarized_messages": (
                                                        compacted.summarized_messages
                                                    ),
                                                    "covered_messages": (
                                                        checkpoint.covered_messages
                                                        if checkpoint else 0
                                                    ),
                                                },
                                            )
                            request_messages = context_messages
                        limits = self.config.context_limits
                        if limits is not None:
                            request_messages, dropped = limits.select(
                                request_messages, registry.definitions,
                                self.context_builder.estimator,
                                prefix_size=fixed_prefix_size,
                                has_summary=checkpoint is not None,
                            )
                        if input_budget is not None:
                            request_messages, globally_dropped, _ = (
                                self.context_builder.fit_to_budget(
                                    request_messages,
                                    registry.definitions,
                                    input_token_budget=input_budget,
                                )
                            )
                            dropped += globally_dropped
                        if dropped:
                            estimated = self.context_builder.estimator.estimate(
                                request_messages, registry.definitions
                            )
                            yield await self._emit(
                                run_id,
                                "context.trimmed",
                                {"step": step, "removed_messages": dropped,
                                 "estimated_input_tokens": estimated},
                            )
                        report = None
                        if self.config.report_context:
                            report = self.context_builder.report(
                                request_messages, registry.definitions, step=step,
                                removed=dropped, memories=memories_used, skills=loaded_skills,
                            )
                            yield await self._emit(
                                run_id, "context.report", report.model_dump(mode="json")
                            )
                        request = ModelRequest(
                            messages=request_messages,
                            tools=registry.definitions,
                            model=agent.model,
                            temperature=self.config.temperature,
                            max_tokens=self.config.max_tokens or (
                                self.config.reserved_output_tokens
                                if (effective_budget.max_total_tokens is not None
                                    or effective_budget.max_cost_usd is not None) else None
                            ),
                        )
                        yield await self._emit(run_id, "model.requested", {"step": step})
                        execution_result: ModelExecutionResult | None = None
                        async for item in model_executor.execute(
                            request,
                            step=step,
                            emit=emit_model_event,
                            emit_text_deltas=(
                                agent.output_type is None and agent.verifier is None
                            ),
                        ):
                            if isinstance(item, ModelExecutionResult):
                                execution_result = item
                            else:
                                yield item
                        if execution_result is None:
                            raise RuntimeError("Model executor ended without a response.")
                        if controller is not None:
                            controller.check()
                        response = execution_result.response
                        if response.usage:
                            total_usage = total_usage + response.usage

                        if response.message.tool_calls:
                            call_ids = [call.id for call in response.message.tool_calls]
                            if len(set(call_ids)) != len(call_ids):
                                raise ProviderError("Model returned duplicate tool call IDs.")
                        structured_output = None
                        if not response.message.tool_calls and agent.output_type is not None:
                            content = response.message.content
                            if not content:
                                reason = "missing_content"
                            else:
                                try:
                                    structured_output = agent.output_type.model_validate_json(
                                        content
                                    )
                                except ValidationError as exc:
                                    reason = (
                                        "invalid_json"
                                        if any(
                                            item["type"] == "json_invalid"
                                            for item in exc.errors(include_input=False)
                                        )
                                        else "schema_mismatch"
                                    )
                            if structured_output is None:
                                yield await self._emit(
                                    run_id,
                                    "output.validation_failed",
                                    {"step": step, "reason": reason},
                                )
                                raise StructuredOutputError(reason)

                        # Register before awaiting persistence: append may commit
                        # and then be cancelled before it returns.
                        pending_tool_calls.update(
                            (call.id, call) for call in response.message.tool_calls
                        )
                        if response.message.tool_calls:
                            await self.session_store.append_message(session.id, response.message)
                            context_messages.append(response.message)
    
                        if not response.message.tool_calls:
                            result = RunResult(
                                run_id=run_id,
                                session_id=session.id,
                                output=response.message.content or "",
                                steps=step,
                                tool_calls=total_tool_calls,
                                usage=total_usage,
                                metrics=meter.snapshot(),
                                structured_output=structured_output,
                                context_report=report,
                            )
                            if agent.verifier is not None:
                                accepted = await agent.verifier(
                                    result.model_copy(deep=True),
                                    tool_context.model_copy(deep=True),
                                )
                                if accepted is not True:
                                    yield await self._emit(run_id, "outcome.rejected", {})
                                    raise OutcomeVerificationError("Final outcome was rejected.")
                                yield await self._emit(run_id, "outcome.verified", {})
                            await self.session_store.append_message(session.id, response.message)
                            await self.session_store.finish_run(run_id, "completed")
                            finalized = True
                            yield await self._emit(
                                run_id,
                                "run.completed",
                                {"steps": step, "tool_calls": total_tool_calls},
                                result=result,
                            )
                            return
    
                        for call_index, call in enumerate(response.message.tool_calls):
                            if total_tool_calls >= tool_limit:
                                tool_result = ToolResult(
                                    tool_call_id=call.id,
                                    name=call.name,
                                    content=(
                                        f"Tool call limit ({tool_limit}) reached; "
                                        "this call was not executed."
                                    ),
                                    is_error=True,
                                    metadata={"error_type": "tool_call_limit"},
                                )
                                await self._tool_lifecycle.append_result(
                                    session.id, context_messages, call, tool_result
                                )
                                pending_tool_calls.pop(call.id, None)
                                yield await self._emit(
                                    run_id,
                                    "tool.blocked",
                                    {"name": call.name, "reason": "tool_call_limit"},
                                )
                                continue
    
                            total_tool_calls += 1
                            yield await self._emit(
                                run_id,
                                "tool.started",
                                {"name": call.name, "tool_call_id": call.id},
                            )
                            # Crossing this boundary means dispatch may have side effects.
                            started_tool_ids.add(call.id)
                            tool_started = perf_counter()
                            tool_result = await dispatcher.execute(
                                call, tool_context, invocation_id=f"{step}:{call_index}"
                            )
                            meter.tool_result(is_error=tool_result.is_error)
                            await self._tool_lifecycle.append_result(
                                session.id, context_messages, call, tool_result
                            )
                            pending_tool_calls.pop(call.id, None)
                            started_tool_ids.discard(call.id)
                            tool_event_data: dict[str, Any] = {
                                "name": call.name,
                                "tool_call_id": call.id,
                                "is_error": tool_result.is_error,
                                "duration_ms": round(
                                    (perf_counter() - tool_started) * 1000, 3
                                ),
                            }
                            for key in (
                                "error_type", "execution_state", "retryable",
                                "artifact_id", "artifact_length", "skill", "skill_revision",
                            ):
                                if key in tool_result.metadata:
                                    tool_event_data[key] = tool_result.metadata[key]
                            if call.name == "elynt_load_skill" and not tool_result.is_error:
                                name = tool_result.metadata.get("skill")
                                if isinstance(name, str) and name not in loaded_skills:
                                    loaded_skills.append(name)
                                    yield await self._emit(run_id, "skill.loaded", {"name": name})
                            yield await self._emit(
                                run_id, "tool.completed", tool_event_data
                            )
    
                    raise RuntimeLimitError(
                        f"Run exceeded max_steps={self.config.max_steps} without a final response."
                    )
            except TimeoutError as exc:
                if finalized:
                    raise
                await self._tool_lifecycle.settle_pending_tools(
                    run_id,
                    session.id,
                    pending_tool_calls,
                    started_tool_ids,
                )
                await self.session_store.finish_run(run_id, "failed", "Run timed out.")
                yield await self._emit(
                    run_id, "run.failed",
                    {
                        "error": "Run timed out.",
                        "metrics": meter.snapshot().model_dump(mode="json"),
                    },
                )
                raise RunTimeoutError("Agent run exceeded its configured timeout.") from exc
            except asyncio.CancelledError:
                if finalized:
                    raise
                await self._tool_lifecycle.settle_pending_tools(
                    run_id, session.id, pending_tool_calls, started_tool_ids
                )
                await self.session_store.finish_run(run_id, "cancelled", "Run cancelled.")
                await self._emit(
                    run_id, "run.cancelled",
                    {"metrics": meter.snapshot().model_dump(mode="json")},
                )
                raise
            except GeneratorExit:
                if finalized:
                    raise
                await self._tool_lifecycle.settle_pending_tools(
                    run_id, session.id, pending_tool_calls, started_tool_ids
                )
                if timeout_scope.expired():
                    await self.session_store.finish_run(
                        run_id, "failed", "Run timed out."
                    )
                    await self._emit(
                        run_id,
                        "run.failed",
                        {
                            "error": "Run timed out.",
                            "metrics": meter.snapshot().model_dump(mode="json"),
                        },
                    )
                    raise RunTimeoutError(
                        "Agent run exceeded its configured timeout."
                    ) from None
                await self.session_store.finish_run(
                    run_id, "cancelled", "Event stream closed."
                )
                await self._emit(
                    run_id, "run.cancelled",
                    {
                        "reason": "stream_closed",
                        "metrics": meter.snapshot().model_dump(mode="json"),
                    },
                )
                raise
            except Exception as exc:
                if finalized:
                    raise
                await self._tool_lifecycle.settle_pending_tools(
                    run_id,
                    session.id,
                    pending_tool_calls,
                    started_tool_ids,
                )
                if isinstance(exc, BudgetExceededError):
                    exc.progress = BudgetProgress(
                        run_id, session.id, meter.snapshot(), reason=exc.reason
                    )
                    yield await self._emit(
                        run_id, "budget.exhausted",
                        {"reason": exc.reason, "session_id": session.id},
                    )
                await self.session_store.finish_run(
                    run_id, "failed", type(exc).__name__
                )
                yield await self._emit(
                    run_id,
                    "run.failed",
                    {
                        "error": "Agent run failed.",
                        "error_type": type(exc).__name__,
                        "metrics": meter.snapshot().model_dump(mode="json"),
                    },
                )
                raise
        finally:
            try:
                resources.close()
            finally:
                self._active_sessions.discard(session.id)

    async def recover_session_tools(
        self,
        session_id: str,
        *,
        owner_scope: str | None = None,
        memory_scope: str | None = None,
    ) -> int:
        """Explicitly seal orphaned tool calls; NEVER re-execute tools.

        The caller must have confirmed that the previous run is no longer active
        and, for multi-process use, hold an external exclusive session lease.
        """
        if owner_scope is not None and not owner_scope.strip():
            raise ValueError("owner_scope must not be blank.")
        if memory_scope is not None and not memory_scope.strip():
            raise ValueError("memory_scope must not be blank.")
        session = await self.session_store.get_session(session_id)
        if session is None:
            raise SessionNotFoundError(f"Session '{session_id}' does not exist.")
        if session.owner_scope != owner_scope or session.memory_scope != memory_scope:
            raise SessionScopeError("Session scopes do not match.")
        if session.id in self._active_sessions:
            raise SessionBusyError("Cannot recover a session with an active run.")
        self._active_sessions.add(session.id)
        try:
            history = await self.session_store.list_messages(session.id)
            history_state = inspect_tool_history(history)
            if not history_state.is_valid:
                raise SessionRecoveryRequiredError(
                    "Tool history is malformed and cannot be repaired safely."
                )
            if history_state.outstanding and not history_state.can_recover:
                raise SessionRecoveryRequiredError(
                    "Only an unresolved tool batch at the end of session history "
                    "can be recovered safely."
                )
            for call in history_state.outstanding:
                result = self._tool_lifecycle.interrupted_result(call, started=True, recovered=True)
                await self._tool_lifecycle.append_result(session.id, [], call, result)
            if isinstance(self.session_store, AbandonedRunRecovery):
                await self.session_store.fail_running_runs(session.id)
            return len(history_state.outstanding)
        finally:
            self._active_sessions.discard(session.id)
