# ADR 0004: Runtime execution boundaries

- Status: Accepted
- Date: 2026-11-19

## Context

The runtime previously combined provider retries, tool-history validation, and
consumer-facing streaming behavior in the main orchestration module. In
particular, yielding directly from inside the run timeout meant that time spent
processing yielded events could consume the runtime's execution budget.

Persisted tool-call history also needed a single definition of valid ordering
and safe tail recovery. Optional cost estimation and in-memory adapters needed
stronger isolation guarantees.

## Decision

- Keep AgentRuntime as the public composition and lifecycle boundary.
- Run the internal event generator behind a bounded asynchronous queue. The
  configured run timeout covers runtime work and queue backpressure, not time
  spent by the consumer processing an already-delivered event.
- Extract provider retry and response-event handling into ModelExecutor.
- Centralize persisted tool-call pairing and recovery eligibility in
  inspect_tool_history.
- Move Tool Result persistence, interruption settlement, and recovery metadata
  into the focused ToolLifecycle component.
- Treat cost estimation as best-effort observability. Failed estimates produce
  unknown costs and never fail an otherwise successful run.
- Serialize SQLite schema migrations with BEGIN IMMEDIATE and re-check schema
  inside the database write transaction.
- Give in-memory stores copy-on-write and copy-on-read behavior.
- Give each event subscriber an independent event snapshot.

## Consequences

The public run and run_stream APIs remain unchanged. RuntimeConfig gains a
stream_buffer_size option. The queue is bounded to preserve backpressure and
avoid unbounded memory growth. Recovery remains explicit and never re-executes
tools; histories with non-tail orphaned calls are rejected rather than
rewritten into an invalid message order.
