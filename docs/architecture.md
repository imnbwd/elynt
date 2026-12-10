# Elynt Architecture

## Product boundary

Elynt is an embeddable Agent Runtime, not a business agent or hosted platform.
Applications define domain behavior, prompts, tools, skills, and user interfaces.
Elynt owns the generic execution lifecycle and the abstractions required to run it.

## Architectural style

Elynt uses a small modular core with ports-and-adapters boundaries:

- Core models describe messages, tool calls, sessions, memories, and run results.
- Runtime orchestrates execution and depends on protocols.
- Provider, storage, tool, and skill implementations are adapters.
- Applications compose the runtime; runtime modules do not import application code.

## Runtime flow

1. Resolve or create a session and start a run.
2. Persist the user message.
3. Build context from agent instructions, selected skills, scoped relevant memories (as untrusted reference data), and session history.
4. Ask the configured ModelProvider for a response.
5. If the response contains tool calls, authorize and execute them sequentially.
6. Persist tool results and continue the loop.
7. Persist the final assistant message and complete the run.

run() and run_stream() share the same execution path. run() consumes the event stream and returns its RunResult.

When `max_context_tokens` is configured, each model request is measured against the approximate input allowance after reserving output tokens. The ContextBuilder drops oldest complete user turns, including any assistant tool calls and tool responses, while retaining the current turn. It does not rewrite or remove persisted session history. An unfit current turn or fixed system/tool context raises ContextBudgetError before contacting the provider. A pluggable TokenEstimator can replace the heuristic estimate.

ToolDispatcher bounds emitted tool output before storing the result. Model retries only occur for explicitly classified transient failures **before any stream event** is emitted; delays are bounded exponential backoff, and failures still honor the enclosing run timeout. OpenAI's SDK retries are disabled in the built-in adapter to avoid compounded attempts. Both `context.trimmed` and `model.retrying` lifecycle events are available.

The configured run timeout includes session lookup, creation, history validation,
and run initialization as well as model/tool execution. A timeout during initial
session-store operations raises RunTimeoutError and releases any acquired local
session guard; a run record that might have committed is marked failed.
Terminal cleanup and the consumer's processing of delivered events are outside
the run execution budget. This is not a hard deadline for blocking sync I/O.

SQLite lexical memory searches tokenize only the first 4096 query characters
and at most 64 distinct terms, keeping generated SQL conditions bounded; both
in-memory and SQLite ranking use the same tokenization.

ModelProvider streams must yield zero or more text_delta events followed by
exactly one final response containing an assistant message. Invalid streams
fail before persisting a model response.

Agents may optionally specify a Pydantic BaseModel class using Agent.output_type.
Its JSON Schema is included in the fixed system context, which is subject to
ordinary context budgeting. Tool calls work as before; only final responses
undergo Pydantic validation. Invalid JSON, missing content or schema mismatches
emit output.validation_failed, raise StructuredOutputError and fail the run
without persisting the malformed assistant reply. Structured runs do not stream
unvalidated text deltas, and there is no implicit repair/retry.
RunResult.output remains the original JSON string; the validated
RunResult.structured_output is a live-only Python instance excluded from event
JSON because the application-specific model class cannot be reconstructed from
persistent storage without application code.

RunExecutor keeps session lookup/scope validation and the history/start-run check in
small private methods; they share the existing timeout and session guard with
the execution loop. This does not change the public run API or storage protocols.
RuntimeConfig rejects non-finite timeouts, retry delays, summary ratios and
temperatures to prevent invalid timing and provider settings.

Filesystem SkillRegistry discovery publishes a complete path snapshot only on
success. Explicit rediscovery drops deleted entries; loading a missing cached
skill refreshes the index. Skill instructions are still loaded from disk on demand.

Only one run per session can execute at a time within a single AgentRuntime instance. Concurrent attempts raise SessionBusyError without modifying conversation history. This is an in-process guard, **not** a distributed lease: multi-process deployments must coordinate at the application/storage layer. Streaming text deltas are published to consumers without individual database commits; completed messages and lifecycle events are persisted.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| core | Stable domain models, Agent definition, exceptions |
| runtime | Agent loop, context construction, lifecycle |
| policies | Tool authorization contracts and default policy |
| models | Provider protocol and provider adapters |
| mcp | Optional MCP client tool adapter |
| tools | Tool schema, registry, validation, dispatch |
| skills | Skill metadata, source protocol, filesystem loading |
| memory | Long-term memory interface and stores |
| sessions | Session/message/run persistence |
| observability | Lifecycle event recording, run metrics and optional price calculator |

## Dependency rules

- Runtime may depend on core and declared protocols.
- Adapters may depend on core models, but must not import runtime engine internals.
- Core must not depend on providers, databases, or third-party agent frameworks.
- In-memory Session, Memory and Summary stores are part of the core installation.
  SQLite adapters are opt-in via `elynt[sqlite]` and are imported on demand.
  Applications select durable stores explicitly; storage contracts and SQLite
  database schemas are unchanged.
- Event subscribers are isolated: subscriber exceptions do not fail an agent run.
- Runtime dependencies and RuntimeConfig are bound at construction; create a new runtime to replace them.
- EventBus/HookRegistry preserve synchronous order. An opt-in AsyncEventExporter
  supports bounded queues, background export and deterministic shutdown when
  external observation must not block the run.
- Tool execution is sequential in P0 to preserve deterministic ordering.
- Optional ToolMiddleware wraps authorized invocations with a one-call
  continuation inside the existing timeout, cancellation and error boundary.
- Optional MCPTool adapters reuse connected MCP Client transports without
  introducing any mandatory MCP dependency into the Runtime core.

## Usage accounting and monitoring

Each run has an independent RunMeter. It records model attempts, successful
responses, retries, successful/failed summarizer calls, executed tool calls
and duration using monotonic elapsed-time measurements. Main-model usage
continues to populate RunResult.usage, while RunResult.metrics maintains
main/summary counters separately. Summary model calls are observed through
an optional protocol method, not by coupling the Agent Loop to a concrete
provider.

CostCalculator is an optional port. StaticCostCalculator uses only explicitly
supplied USD per-million-token rates; missing rates, absent usage or failed
inference attempts make aggregate cost unknown. The emitter publishes numeric
operation metadata and does not add prompts, tool outputs or summary content
to new telemetry events. EventBus subscribers can adapt these metrics to
third-party systems without requiring an SDK in the core.

## Optional conversation summarization

Long conversation compaction is opt-in via `AgentRuntime(summarizer=...)`
and `RuntimeConfig(max_context_tokens=...)`. ContextCompactor only summarizes
older complete user turns in bounded batches, leaving recent turns and active
tool call/result pairs intact. A `SummaryCheckpoint` stores the rolled-up
summary and number of original session messages covered, keyed by session ID.
SQLiteSummaryStore makes the checkpoint durable across runtime restarts. Original
session history remains append-only and intact, and no intermediate generated
summary is written into it. On summarization failure, runtime falls back
to whole-turn trimming. A model-backed implementation is provided but not required.

## Deliberate P0 limits

- No multi-agent orchestration, workflow engine, subagents, or background workers.
- No vector database or embedding dependency; SQLite memory uses literal text matching.
- No automatic memory extraction. Applications explicitly call runtime.remember().
- No automatic skill selection. Applications declare skill names on Agent.
- No automatic tool replay or distributed session lease. Explicit interrupted-tool
  recovery and optional context summarization are already supported.
- REQUIRE_APPROVAL is surfaced as a structured tool error until an application supplies an approval workflow.
