# ADR 0010: Run resource budgets and outcome verification

- Status: Accepted (partially superseded by ADR 0012)
- Date: 2026-11-28

Budgets are opt-in, immutable, and run-local. Default limits cannot be loosened by
a run override. Provider attempts, including retries, are checked before dispatch.
Token and USD limits use estimates and known usage; missing required accounting
fails closed. Provider-side token enforcement is not guaranteed. Model-backed
summarization exposes a preflight request through BudgetAwareSummarizer (ADR 0012);
summarizers without that boundary remain disabled under model/token/cost budgets.
Existing checkpoints may still be used.

A verifier is an application-owned async callable taking an isolated candidate
RunResult and RunContext. It runs after schema validation and before saving a
final assistant message. Rejection fails the run; no tool or model replay.
Unverified text deltas are suppressed. A verifier should be read-only and bounded
by the enclosing run deadline; it is not a substitute for tool authorization.

Budget exhaustion uses the existing failure lifecycle and reports a reason and
metrics. It does not represent partial outputs as successful results.
