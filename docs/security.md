# Security and Execution Boundaries

Elynt is an execution runtime. Applications are responsible for deciding which tools are exposed and what data those tools can access.

## Tool access

- Only register tools that the application is willing to let the model request.
- The default AllowAllPolicy authorizes every registered tool. Use a custom ExecutionPolicy to restrict sensitive operations by tool name, arguments, agent, or run metadata.
- DENY and REQUIRE_APPROVAL do not invoke the tool. In P0, REQUIRE_APPROVAL returns a structured tool error; it does not pause the run or provide a built-in approval UI.
- Tool calls execute sequentially.
- Every persisted batch of tool calls is settled even on cancellation; started calls remain outcome-unknown. New runs are blocked by orphaned calls until explicit, authorized `recover_session_tools()` repair. Never automatically retry side-effecting tools. Multi-process repair requires an external exclusive session lease.
- Tool arguments are validated against a generated Pydantic schema.
- Configure per-tool and total-run timeouts. Synchronous tools run in a worker thread so they do not block the event loop. A tool timeout is always reported as an unknown outcome: the operation may still be running or may already have completed. The model is told not to retry automatically; applications should verify external state before deciding what to do next.
- Tool results are capped by `max_tool_output_chars` before persistence or model context assembly, limiting accidental long output, not the tool's resource use or access permissions.
- Opt-in `max_context_tokens` provides approximate input budgeting, not a guarantee of a model's actual tokenization. Oversized instructions, tool descriptions, or latest turns fail explicitly rather than getting silently dropped.
- Retryable provider failures are retried only before emitting a stream event. Tool execution itself is never retried by Elynt.
- A tool function may declare a keyword-only parameter annotated as ToolExecutionContext; Elynt injects trusted run/session/call identifiers and an idempotency_key. The key is stable for the same run-local invocation identity (model step and call position, not merely the provider's call ID), so a tool can reuse it for retries within the same invocation. A new model-generated tool call receives a new key, even if the provider repeats an ID in a later turn. Applications that need deduplication across separate model calls must expose and validate an application-level idempotency token and enforce it at the downstream service.
- Unexpected exceptions after tool/middleware dispatch begins are conservatively treated as outcome-unknown and non-retryable. Pre-dispatch exceptions are classified as not_started. Neither a thrown exception nor a timeout proves an external side effect was rolled back.
- Model-facing tool failures use a generic message. Elynt logs only the tool name and exception type by default; it does not log raw exception messages, arguments, or payloads. Tool implementations may add application-controlled diagnostics, subject to the application's data-handling policy.

## Provider lifecycle

- BaseModelProvider supports aclose() and async context-manager use; the default close operation is a no-op for stateless providers.
- OpenAICompatibleProvider closes its SDK client through aclose() and closes an active response stream on normal completion, failure, or cancellation.
- The application owns the lifetime of an injected provider. AgentRuntime does not close a provider that may be shared by other runtimes; close it explicitly or use it as an async context manager.

## Data and observability

- Do not put API keys or secrets in Agent instructions, tool descriptions, event metadata, or memory content.
- Tool outputs are persisted as session messages. Lifecycle event payloads are persisted separately; per-token `text_delta` events are transient, and `tool.completed` events omit output content. Avoid returning secrets from tools.
- Event handlers should avoid logging complete prompts, tool arguments, or sensitive outputs unless the application has an explicit data-handling policy.
- SQLite files contain conversation and memory data. Protect them with appropriate filesystem permissions and retention policies.
- Memory-enabled runs require an explicit `memory_scope`. Supply trustworthy, tenant/user-scoped values; do not use user-provided free-form strings as authorization identities. Memory search and delete are scoped, including for in-memory adapters.
- Sessions optionally bind immutable trusted `owner_scope` and `memory_scope`; both must match on reuse. Legacy unscoped sessions cannot be adopted by a scoped caller. Applications must authenticate callers and pass scopes server-side. Direct storage access remains trusted.
- Summary checkpoints bind to the same owner; sqlite and in-memory MemoryStore upserts cannot move existing memory IDs across scopes.
- Retrieved memories are supplied as untrusted reference context, not elevated to the system instruction role.
- Built-in stores atomically claim one active run per session. SQLite serializes
  the claim across database connections; use an appropriate shared database and
  trusted deployment. Custom shared stores must implement equivalent atomic
  start_run semantics. Abandoned run records require explicit recovery; never
  assume a timed-out external tool stopped. Explicit repair still requires an
  externally exclusive lease when multiple workers can access the session.

## Telemetry data handling

- New model/tool/summary measurement events include durations, usage, model name, tool name and cost estimates, not raw prompts, tool arguments, tool outputs or generated summaries.
- Costs are approximate and rely on caller-provided rates and complete provider usage. On an unmeasured call, the total is unknown, not zero.
- `RunMetricsRecorder` stores only numeric aggregate metrics per run. Generic `RunRecorder` retains deep-copied event snapshots, including streamed content, and therefore requires a stricter privacy policy.
- Failures are surfaced by error type in new terminal telemetry, without raw exception messages.
- External exporters should still define access controls, retention, sampling and cardinality limits; trace IDs and customer identifiers must not be treated as universally safe to log.

## Summary safety

- Conversation summaries are generated from potentially untrusted user and tool content. They are inserted as labeled user-level reference material, never system instructions; an imperfect summary may still lose context or carry adversarial wording.
- Model-backed summaries are additional model calls; choose an appropriate provider and retention/security policy. Summary tokens and costs are separate from RunResult usage.
- Summaries may contain confidential conversation information and must use the same access controls and storage retention as session data.
- Failed summarization falls back to whole-turn context trimming and does not remove original persisted history.
- Lexical memory ranking does not change authorization: the MemoryStore still requires explicit trusted scopes.

## Trust model

Elynt does not sandbox Python functions. Only register trusted application code. Untrusted code execution requires a separate sandbox adapter and is outside P0.


## MCP and tool middleware trust boundaries

- MCP endpoints and local subprocesses must be explicitly approved and
  authenticated by the host application, not chosen from untrusted model text.
- MCP schemas/descriptions/tool content are untrusted reference data, not
  high-priority instructions. Use Elynt ExecutionPolicy to authorize every call.
- Middleware is invoked after authorization. It cannot select another tool,
  and the next callback may be called only once to prevent accidental replay.
  If middleware changes arguments, the effective invocation is authorized again
  before reaching the target. Policies should be safe to evaluate repeatedly.
- A remote MCP is_error is reported as a failed tool result, with uncertain
  side effects and a nonretryable status. Raw error content is not returned.
- Rich non-text data is not inserted into model context; clients requiring
  multimodal handling should provide a specialized adapter.
- The host application owns client lifecycle and credential transport. Tool
  timeouts cannot guarantee remote cancellation.
