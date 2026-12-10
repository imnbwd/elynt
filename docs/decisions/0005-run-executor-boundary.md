# ADR 0005: Separate run execution from the runtime facade

- Status: Accepted
- Date: 2026-11-19

## Context

AgentRuntime had become responsible for both application composition and the
complete run lifecycle. Its implementation included session validation and
locking, context assembly, model/tool orchestration, timeout and cancellation
settlement, and interrupted-tool recovery. This made the public entry point a
large coordination object and made execution behavior harder to isolate.

## Decision

- Keep AgentRuntime as the public facade and composition root.
- Move one-run orchestration, stream isolation, session execution locking,
  timeout/cancellation handling, and explicit tool recovery into RunExecutor.
- Let AgentRuntime own dependency construction and event publication through
  its existing event bus and hook registry.
- Inject the event publisher into RunExecutor as a narrow callback rather than
  making the executor depend on EventBus or HookRegistry.
- Preserve run(), run_stream(), recover_session_tools(), constructor arguments,
  and existing dependency attributes.
- RuntimeConfig was initially kept in engine.py. ADR 0007 supersedes this
  placement and moves it to runtime/config.py to remove reversed dependencies.
- Keep the compactor property synchronized with the executor so existing
  configuration-time customization remains effective.

## Consequences

AgentRuntime becomes a small facade while RunExecutor owns the operational
lifecycle of a run. Execution logic can be tested and evolved independently
without changing the public API. The executor remains an internal runtime
component and is not added to the top-level public exports.
