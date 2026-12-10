# Usage, Cost and Observability

Elynt uses a **small internal event/metrics contract**, rather than requiring
an OpenTelemetry SDK for every application. The design follows the OpenTelemetry
GenAI convention of separating inference durations and input/output token
usage, with a distinction between logical model requests and individual attempts.
See https://opentelemetry.io/docs/specs/semconv/gen-ai/

## What is recorded

- `RunResult.usage`: provider-reported **main agent** token usage only
  (backward compatible).
- `RunResult.metrics.model_usage` and `.summary_usage`: independent input,
  output and total token aggregates.
- `RunResult.metrics.model_attempts`, `.model_calls`, `.model_retries`,
  `.summary_calls`, `.summary_failures`, `.tool_calls` and `.tool_errors`.
- `RunResult.metrics.duration_ms`: execution-loop elapsed time (monotonic clock; excludes initial session lookup/creation).
- `RunResult.metrics.model_cost_usd`, `.summary_cost_usd` and
  `.total_cost_usd`: optional Decimal estimates; may be `None`.
- `usage_complete`: False if a successful response omitted usage, a model
  request failed (even if a later retry succeeded), or a custom summarizer did
  not report usage.

`model.responded`, `summary.model_called` and `tool.completed` include
duration measurements in milliseconds; summary events include provider-reported
usage if available. `model.retrying` includes the failed attempt's duration.
`run.failed` and `run.cancelled` carry partial aggregates for diagnostics.
Duration includes client-side runtime overhead, not exclusively network RTT.

## Explicit rate configuration

Use `StaticCostCalculator` with application-maintained `TokenPrices`
expressed as Decimal USD per million tokens. Each model has separate input and
output rates; the caller must update them when provider prices change.
No rate table, network lookup or cached provider pricing is built in.

Unknown rates or missing Token usage return `None` rather than zero. The
`usage_complete` flag helps distinguish complete provider-reported accounting
from partial model usage. The estimate does not currently include cache-specific
pricing, multimodal tokens, fixed per-request fees, or any SDK/provider charges.

## Summarizer usage

`ModelContextSummarizer` retains its `summarize(...)->str` API, while also
offering `summarize_with_metrics(...)->SummaryOutput`. A custom summarizer that
exposes the latter can return `usage` and `model`. Runtime aggregates
summary usage separately so main-model totals do not change. If a custom
summarizer reports no usage, its cost is unknown.

## Subscriber and privacy guidance

Subscribe to `EventBus` to build traces, histograms or an optional
OpenTelemetry adapter. `RunMetricsRecorder` stores only terminal numeric
metrics, keyed by run ID. It intentionally does not persist prompts, tool
arguments, model completions or summary text.

`RunRecorder` is a full event recorder: it captures token-delta events, so
do not use it as a privacy-filtered exporter. Avoid high-cardinality dimensions
such as raw message text, tool arguments or user identifiers in monitoring
labels. Protect persisted SQLite event data and implement retention and access
controls when exporting metrics.

## Inspect persisted runs

Use `await runtime.list_runs(session_id, owner_scope=...)` to locate run IDs,
and `await runtime.inspect_run(run_id, owner_scope=..., offset=0, limit=100)`
to inspect the ordered event timeline and stored status. Supply both trusted
owner and memory scopes when the session is scoped. Follow next_offset for
additional pages. By default final answer content is omitted and terminal
metrics remain available. Set include_output=True only for authorized callers
who need the final answer. Tool metadata and event data can still be sensitive;
this is not an anonymization/export API. Reads never invoke models or tools.
Legacy custom stores may implement the optional RunInspectionStore protocol;
no new required SessionStore method is introduced.
