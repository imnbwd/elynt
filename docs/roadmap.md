# Roadmap

## P0 — Runtime Foundation

- [x] Agent definition and execution loop
- [x] Model provider protocol and OpenAI-compatible adapter
- [x] Tool schema, registry, validation, dispatch, and policy
- [x] Filesystem skill discovery and loading
- [x] Session and message persistence
- [x] Explicit long-term memory storage and retrieval
- [x] Context builder
- [x] Event streaming and lifecycle hooks
- [x] SQLite adapters
- [x] CLI utilities, examples, tests, and CI
- [x] Offline-first end-to-end release-review example (Tool, Skill, Memory, Session,
  and typed output) with an opt-in live model mode

## P0 Hardening — Core Correctness

- [x] Explicit memory scope and untrusted retrieval context
- [x] Typed tool argument preservation
- [x] SQLite path normalization and legacy memory scope migration
- [x] Single-instance session concurrency guard
- [x] Transient token-delta events and optional provider streaming usage
- [x] Tests for key error, isolation, and lifecycle paths
- [x] Trusted session owner/memory bindings and scoped memory-upsert protection
- [x] Tool-call batch terminality, interruption history repair and completed-stream finalization

## P1 — Runtime hardening

- [x] Opt-in context token budgeting with whole-turn trimming and pluggable estimator
- [x] Bounded tool result content
- [x] Safe transient provider retries with configurable backoff
- [x] Opt-in incremental context summarization with durable checkpoints
- [x] Shared lexical memory ranking with customizable MemoryRanker
- [x] Explicit unknown-outcome semantics for timed-out tools
- [x] Optional trusted ToolExecutionContext injection with per-call idempotency keys
- [x] Sanitized model-facing tool errors
- [x] Provider client and streaming resource cleanup
- [x] Strict SQLite lexical memory candidate cap and predictable large-limit behavior
- [x] Deep-copy isolation for RunRecorder snapshots
- [x] Nonnegative telemetry values, nonblank identifiers, and runtime-checkable adapter Protocols
- Optional semantic/vector memory adapter
- [x] Explicit skill rediscovery and bounded resource/reference loading
- [x] Scope-checked, paged run inspection and session run listing
- [x] Atomic single-active-run claim in built-in session stores
- [x] Re-authorization of middleware-modified tool arguments
- Deferred: approval workflow, resumable paused runs, offline replay
- [x] Structured token/operation metrics and configurable USD estimates
- [x] Summary-model usage accounting and privacy-minimal terminal metrics recorder
- Optional OpenTelemetry span/export adapter and distributed tracing

## P2 — Ecosystem

- [x] Optional Pydantic structured final output with safe validation errors
- [x] Optional MCP tool adapter with namespace, pagination and discovery limits
- [x] Composable ToolMiddleware with authorization and timeout boundaries
- Extension/plugin loading
- Additional model providers and storage adapters
- Sandbox adapter for untrusted tools

## Future exploration

- Deferred: full execution checkpoint and resume (explicit tool-history repair exists)
- Subagents and multi-agent composition
- Workflow orchestration

Multi-agent and workflow capabilities are intentionally not part of the initial core.

## Intelligent Runtime — next milestone

- [x] Opt-in run budget and provider-attempt preflight checks
- [x] Final outcome verification
- [x] Context report and configurable memory retrieval limit
- [x] Progressive tool and declared-skill loading (initial lexical implementation)
- [x] Bounded run-local artifact references
- [x] Offline synthetic benchmark foundation
- [x] Reference-memory token cap and role-level context estimates
- [x] Optional independent system, schema, history and active-turn context caps
- [ ] Adaptive redistribution of category budgets
- [x] Bounded skill resource reads and metadata descriptions
- [x] Lexical skill discovery and content revision fingerprints
- [ ] Skill version history and rollback
- [x] Temporary file artifact adapter and run-scoped factory
- [ ] Durable cross-run artifact adapter (future)
- [x] Budget-aware built-in model compaction
- [x] Typed budget-exhaustion progress snapshot
- [x] Typed opt-in incomplete outcome return (no extra inference)
- [ ] Optional application-verified partial-answer synthesis
- [x] Expanded offline benchmark cases and directional regression tests
- [ ] Live-model comparison against other runtimes
