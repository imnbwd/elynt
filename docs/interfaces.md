# Extension Interfaces

Elynt uses structural typing so applications can provide their own adapters.

## ModelProvider

Implement complete(request) and stream(request). The stream method yields zero or more text deltas followed by exactly one final response event. Subclass BaseModelProvider to get a default stream implementation based on complete(). Raise `RetryableProviderError` only for transient failures where retrying the request is appropriate. Elynt retries model streams only before they emit the first event; other ProviderError instances fail immediately.

## TokenEstimator

Implement `estimate(messages, tools) -> int` to replace the built-in heuristic. The returned estimate covers messages (including tool calls and results) and registered tool schemas. Import `TokenEstimator` from `elynt.runtime` and pass your implementation to `AgentRuntime(token_estimator=...)` and set `RuntimeConfig(max_context_tokens=...)`. The configured limit includes a reserved output budget: `max_tokens` if set, or `reserved_output_tokens` otherwise.

## Tool

A tool exposes a ToolDefinition and an async invoke(arguments) method. FunctionTool adapts ordinary sync or async Python callables and derives a Pydantic JSON Schema from their signatures. ToolDispatcher caps serialized output at `RuntimeConfig.max_tool_output_chars`, adding a visible truncation marker and metadata when exceeded.

## ContextSummarizer and SummaryStore

`ContextSummarizer.summarize(messages, previous_summary) -> str` is called
only for complete older turns. `ModelContextSummarizer` is an optional adapter
using `ModelProvider.complete()`; supply a separate model if desired.
`SummaryStore.get(session_id)` / `save(checkpoint)` stores the cumulative
summary with an append-only history offset. InMemorySummaryStore and
SQLiteSummaryStore are provided. Checkpoints are scoped by session ID and
must be invalidated if applications rewrite or truncate session history.
Summary content is untrusted reference data, never a system instruction.

## MemoryRanker

`MemoryRanker.score(query, memory) -> float` is a replaceable lexical ranking
hook. In-memory and SQLite memory adapters sort positive-relevance matches
by score, then recency. SQL candidate prefiltering is bounded for predictable
local SQLite costs; use a custom MemoryStore for vector/semantic retrieval.

## MemoryStore

Implement `save(memory)`, `search(query, limit, *, scope)`, and `delete(memory_id, *, scope)`. `Memory.scope` identifies its owning namespace. Pass `memory_scope` to every memory-enabled run; pass the same scope to `remember(..., scope=...)`. Scope should be constructed from trusted application identity, for example tenant and user IDs. The built-in SQLite adapter performs literal text matching within a scope; semantic retrieval can be implemented by an external adapter. Pre-scope persisted records are isolated in `__legacy__`.

## SessionStore

Implement session creation/lookup, message persistence, run lifecycle persistence, and event persistence. SQLiteSessionStore and InMemorySessionStore are provided.

## ExecutionPolicy

Implement authorize(tool_call, run_context) and return ALLOW, DENY, or REQUIRE_APPROVAL. The runtime treats non-ALLOW decisions as structured tool errors and never invokes the tool.

## SkillSource

Implement load(name) and return a Skill containing metadata and instructions. SkillRegistry is the built-in filesystem implementation.

## CostCalculator and run metrics

Implement `CostCalculator.estimate_usd(model, usage) -> Decimal | None`, or
use `StaticCostCalculator` with explicit per-million-token `TokenPrices`.
The runtime returns `RunResult.metrics` with model/summary usage separated,
attempt and retry counts, elapsed milliseconds, completeness and optional
cost totals. Missing usage or unknown rates remain `None`; no prices are
fetched automatically. A custom summarizer may implement
`summarize_with_metrics(...)` and return `SummaryOutput` to expose
provider-reported usage without breaking existing `summarize()` callers.

## Event and Hook handlers

Handlers receive RunEvent objects. They may be synchronous or asynchronous. Subscriber failures are logged and isolated from the execution path.
