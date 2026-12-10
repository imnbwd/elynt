# ADR 0002: Trusted Session Owner and Memory Scope

- Status: Accepted
- Date: 2026-11-18

## Decision

Elynt binds each session to an optional immutable `owner_scope` and a separate
optional `memory_scope`. The application, after authentication/authorization,
provides these values on every `AgentRuntime.run()` / `run_stream()` invocation.

- For an existing session, **both** values must match exactly before mutating
  history, loading memory, or requesting a model response.
- `owner_scope=None` denotes legacy **single-tenant/unscoped** operation. It is
  not a wildcard. Legacy sessions cannot be claimed from a scoped caller;
  explicitly create new scoped sessions in multi-tenant applications.
- `memory_scope` is a stable session binding even when memory retrieval is not
  enabled. Memory-enabled agents still require the explicit scope on every run.
- SQLite and in-memory memory stores reject an upsert that would move an
  existing memory ID into another scope.
- Context summary checkpoints track `owner_scope`; persistent stores reject
  accidental ownership changes. Prior checkpoint records migrate to `None`.

## Boundaries

This is **runtime invocation** hardening, not an authentication service and
not SQL row-level security. Direct access to underlying stores remains trusted,
as does the caller that can construct arbitrary `owner_scope` inputs.
Authenticated applications should validate principal/tenant and bind scopes
server-side (never accept a client's arbitrary scope as proof of identity).
Multi-process runs still require an external session lease.

## Compatibility

Existing single-tenant calls using no owner scope continue to work. The
additional kwargs to SessionStore.create_session are only passed when scopes
are set. Existing unscoped sessions remain unscoped; to adopt isolation, start
a new scoped session. This is intentionally fail-closed rather than silently
migrating history.
