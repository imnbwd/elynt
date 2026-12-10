# ADR 0001: Small Modular Runtime

- Status: Accepted
- Date: 2026-11-17

## Context

Elynt is a reusable Python Agent Runtime that should support multiple independent applications. It should not become a domain-specific agent or require a large orchestration framework.

## Decision

Use a small modular architecture with structural Protocol interfaces and replaceable adapters. Keep one sequential Agent Loop in the runtime. Use Pydantic for boundary validation and normalized data models, SQLite for initial local persistence, and an OpenAI-compatible provider as the first concrete model adapter.

## Consequences

- Applications can replace providers and stores without changing the execution engine.
- Tool execution remains sequential and deterministic in P0.
- Advanced orchestration, vector retrieval, checkpointing, and approval workflows are deferred.
- The public API remains intentionally small while extension points are explicit.
