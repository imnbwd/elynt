# ADR 0008: Bounded memory retrieval and stricter domain values

- Status: Accepted
- Date: 2026-11-20

## Context

SQLiteMemoryStore previously used max(limit, max_candidates), so a large caller
limit bypassed the configured retrieval budget. RunRecorder returned shallow
copies and stored caller-owned event objects, allowing later mutations to alter
previously recorded telemetry. Several numeric fields and domain identifiers
accepted invalid values, making adapters responsible for catching them.

## Decision

- SQLiteMemoryStore always limits SQL candidate retrieval to max_candidates.
  Results are capped at min(requested limit, max_candidates), and ranking runs
  on the bounded candidate pool. The store is intentionally a bounded lexical
  retrieval adapter, not an exhaustive global relevance search. Selection
  prioritizes recent candidates before relevance ranking.
- RunRecorder deep-copies events on both insertion and reading. It remains an
  in-memory diagnostic utility; deep-copy isolation is not durable storage.
- Usage and RunMetrics numeric counters and RunResult counts must be
  nonnegative. RunMetrics.duration_ms must also be finite.
- Reject blank tool names/IDs and memory/session scope identifiers at creation.
  Keep the legacy memory scope default and optional unscoped sessions.
- Make existing ModelProvider, MemoryStore, and SkillSource Protocols
  runtime-checkable for adapter capability discovery. Runtime checks verify
  attribute presence, not signatures or semantic correctness; Pyright and
  unit tests remain the stronger safeguards.

## Consequences

Memory query costs are bounded even with arbitrarily high requested limits.
Applications needing exhaustive search or semantic retrieval should implement
a separate MemoryStore adapter. Historical records with invalid values now
fail validation rather than silently propagating corrupted state.
