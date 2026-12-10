# Development Guidelines

## Project principles
- Keep the runtime core small, explicit, and independent of concrete providers.
- Prefer composition and narrow Protocols over inheritance-heavy frameworks.
- Business logic belongs in applications, not in Elynt.
- Do not add dependencies without a concrete need.
- Preserve async-first APIs and deterministic tests.

## Architecture boundaries
- core contains domain models, agent definitions, and exceptions.
- runtime contains orchestration and depends on protocols.
- models contains provider contracts and provider adapters.
- tools contains tool contracts, registration, validation, and dispatch.
- skills, memory, and sessions own their respective persistence/loading concerns.
- adapters must not import runtime engine internals.
- observability must not change execution semantics.

## Implementation rules
- Add type annotations to public APIs.
- Validate external input at boundaries.
- Never execute tool calls concurrently unless an explicit future API opts into it.
- Tool failures should become structured tool results so the model can recover.
- Enforce timeouts and execution limits.
- Do not log secrets, API keys, or full sensitive payloads.
- Add unit tests for behavior and integration tests for persistence/provider boundaries.
- Keep examples runnable and documentation aligned with the public API.

## Quality checks
- uv run pytest
- uv run ruff check .
- uv run pyright src

## Change discipline
- Prefer small, reviewable changes.
- Record material architectural changes in docs/decisions.
- Avoid speculative abstractions and premature multi-agent/workflow features.
