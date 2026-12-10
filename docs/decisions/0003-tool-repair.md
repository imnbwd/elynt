# ADR 0003: Tool-call terminality and explicit recovery

- Status: Accepted
- Date: 2026-11-18

## Decision

A model response containing tool calls is persisted as one assistant message.
As soon as persistence finishes, all calls in the batch are registered as
pending **before** any tool is invoked. A returned/blocked tool produces exactly
one corresponding tool message; on cancellation, timeout, or run failure,
every still-pending call is given a terminal *interrupted* result.

Started tools are reported as `outcome unknown`, because remote side effects
may have occurred. Not-started calls are marked `not_started`. The runtime
never automatically replays an interrupted tool.

Unexpected process termination can leave persisted history with an assistant
tool call and no corresponding tool response. Elynt checks for unmatched calls
before starting a subsequent run, and raises `SessionRecoveryRequiredError`.
An application may call `recover_session_tools(session_id, owner_scope=...,
memory_scope=...)` **only after confirming the earlier run has stopped**.
This operation appends synthetic interrupted results and is idempotent.

The explicit repair path is intentionally preferable to silent replay or
automatic fixing when a session may be concurrently used in multiple workers.
The per-runtime guard only protects one Python instance. Distributed applications
must hold an exclusive external session lease when repairing.

Closing the event stream after a completed run must not rewrite its status
to cancelled. The runtime distinguishes terminal completed state from a
premature stream close.

## Limitations

This is *history repair*, not exactly-once external execution. An interrupted
synchronous tool can outlive Python cancellation in a worker thread. Adapters
need an idempotency key/side-effect contract to offer stronger guarantees.
Explicit recovery also marks abandoned `running` run records as failed when
the configured SessionStore implements the optional AbandonedRunRecovery
protocol (both built-in stores do). No automatic recovery occurs on normal
run startup. Recovery currently has no separate run-event row;
the appended synthetic tool messages provide an audit trail.
