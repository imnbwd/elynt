# ADR 0013: Context caps and explicit incomplete outcomes

- Status: Accepted
- Date: 2026-11-28

Context category caps are optional estimates, enforced before dispatch. System
instructions, schemas and current turns are protected; only older complete turns
and optional summaries are discarded. History selection does not rewrite persisted
messages or the compactor's checkpoint. The existing memory budget remains separate.
Global context budgeting is still applied after category selection.

The original run API continues to raise budget errors. run_outcome is an opt-in
facade returning either the existing completed RunResult or BudgetProgress with an
explicit reason. It does not invoke a new model, generate an unverified answer,
or suppress unrelated failures. Applications may use the authorized transcript
to build a domain-specific partial answer separately.

Offline benchmarks use scripted providers with outcome checks, not simulated
success flags, and compare variants under the same scenario. Token figures are
heuristic estimates. Live-model and competitor comparisons remain separate work.
