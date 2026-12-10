# Persistence Model

The SQLite session adapter stores four logical entities:

- sessions: session identity, owning agent, metadata, and timestamps.
- messages: ordered normalized messages belonging to a session.
- runs: execution status and timing/error information.
- run_events: append-only lifecycle event payloads for a run.

A Session owns ordered Messages and Runs; each Run owns append-only RunEvents.
A Run starts in `running` and becomes `completed`, `failed`, or `cancelled`.
Terminal records are not rewritten by later cleanup. Run events are diagnostic
records, not the source of truth for conversation history.

Optional context_summaries records contain the session ID, cumulative summary,
and number of original messages that it covers. They are written separately from
session history. Creating an SQLiteSummaryStore with the same database file is
sufficient to initialize this table; no change to SessionStore is required.
A checkpoint is only valid while session history is append-only.

The SQLite memory adapter stores memories with a required lookup `scope`, content, and a serialized model payload. New callers should provide explicit tenant/user-scoped identifiers through `remember(..., scope=...)` and `run(..., memory_scope=...)`. Older databases automatically acquire a scope column with value `__legacy__`; old records are not returned for new scopes.

Session and memory adapters accept independent database paths. They can point to the same SQLite file because they use separate tables.

SQLiteMemoryStore is a bounded **recent-candidate** lexical search adapter. It
retrieves at most `max_candidates` scoped records that satisfy the SQL term filter,
then applies its injected MemoryRanker to that fixed pool and returns no more than
`min(limit, max_candidates)` results. A large requested limit cannot bypass this
bound. Older records outside the recent candidate pool will not be ranked. Choose
a different MemoryStore adapter if exhaustive or semantic recall is required.

Messages and events are stored as version-tolerant JSON payloads rather than one SQL column per field. This keeps the adapter small while retaining the ability to evolve internal models. A future schema migration mechanism should be introduced before promising long-term database compatibility.

Core Pydantic models reject negative token/run metrics and blank tool/scope
identifiers when constructed or deserialized. Existing persisted records with
invalid values fail validation; values are not silently repaired. In-memory
Pydantic instances remain mutable for compatibility, so application code must
not treat model instances as immutable security boundaries.
