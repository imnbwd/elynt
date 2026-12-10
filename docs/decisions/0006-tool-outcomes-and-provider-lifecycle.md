# ADR 0006: Tool execution outcomes and provider resource ownership

- Status: Accepted
- Date: 2026-11-19

## Context

A timed-out tool may have completed an external side effect even when its
coroutine or caller stops waiting. Returning an ordinary failure encourages
unsafe retries. Raw exception messages can also contain credentials, request
data, or other sensitive values.

Provider adapters may own HTTP clients and streaming responses that need an
explicit asynchronous cleanup lifecycle. The runtime receives providers as
injected dependencies and cannot assume exclusive ownership.

## Decision

- A tool timeout returns a structured error with execution_state=unknown and
  retryable=false. Its model-facing message says not to retry automatically
  and to verify the external effect first.
- Model-facing tool failures never include raw exception text. Default logs
  contain the tool name and exception type only.
- Tools may opt into a keyword-only ToolExecutionContext parameter. It is
  excluded from the model-visible JSON schema and includes run, session, tool
  call, and a deterministic per-call idempotency key.
- The key is stable for the same run-local invocation identity. It incorporates
  the model turn and call position in addition to the provider call ID, since
  some providers reuse generated call IDs across model turns.
- Direct ToolDispatcher callers can pass a stable invocation_id when they
  need this uniqueness guarantee. Repeating that identity reproduces the key.
- The key supports safe retries inside one tool invocation; it does not
  deduplicate a new model-issued tool call. Cross-call idempotency remains
  an application/downstream contract.
- BaseModelProvider exposes aclose() and async context-manager support.
  Resource-owning adapters override aclose() and close active streams in a
  finally block.
- The application that injects a provider owns its lifetime. AgentRuntime
  does not close potentially shared provider instances.

## Consequences

Tool timeout behavior is safer and machine-readable without introducing
automatic replay or claiming exactly-once execution. Existing tools and
providers remain compatible: context injection and provider cleanup are
optional. Applications can adopt idempotency incrementally.
