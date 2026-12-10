# ADR 0014: Essential runtime reliability

- Status: Accepted
- Date: 2026-11-28

Add bounded, scope-checked run inspection by reusing the persisted run/event
tables. A narrow optional read-side protocol keeps existing custom adapters
compatible. Default inspection omits final answer content but retains event
metadata and metrics; it is not a redaction guarantee for arbitrary custom data.

Claim a session at the storage boundary before reading its tool history.
SQLite uses a short BEGIN IMMEDIATE transaction, not a process-global lock.
Terminal writes do not rewrite terminal records. A stale running record blocks
new execution until the host explicitly confirms it is safe to recover.
Recovery is not a distributed lease protocol; the existing requirement for an
external exclusive recovery lease remains.

Re-authorize middleware-adjusted arguments immediately before target invocation.
Keep sequential tool execution and fail-closed approval semantics. Do not add
a replay engine, durable execution checkpoint/resume, general-purpose testing
SDK, parallel scheduler, or approval workflow without a concrete need.
