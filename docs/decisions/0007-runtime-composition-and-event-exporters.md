# ADR 0007: Runtime composition and event exporter lifecycle

- Status: Accepted
- Date: 2026-11-19

## Context

After RunExecutor was extracted, RuntimeConfig was still defined in the facade,
forcing a reverse type-only dependency. AgentRuntime also retained writable
references to stores, providers, and event infrastructure. Replacing a store
reference on the facade silently left RunExecutor pointing to the old store,
splitting persisted messages and events across different dependencies.

EventBus and HookRegistry are intentionally sequential, but slow external
observers can consume the run's execution timeout.

## Decision

- Move RuntimeConfig to runtime/config.py and make it a frozen dataclass.
  Re-export the same class through engine.py and public package modules.
- Bind composition dependencies once; reject reassignment after construction.
  Keep the ordinary mutation APIs of injected registries, stores and event buses.
- Preserve the existing compactor assignment escape hatch for integrations and
  tests, synchronizing its reference while idle and rejecting changes during a run.
- Keep existing EventBus and HookRegistry behavior for in-process observability.
- Add opt-in AsyncEventExporter with explicit start/close lifecycle, one FIFO
  worker, deep-copied events, configurable bounded overflow and drain deadline.
  Invoke synchronous sinks in a worker thread and bound the cancellation wait
  with the same shutdown deadline. A non-cooperative in-flight handler may
  continue after shutdown; log this rather than blocking indefinitely.
- Do not close resources injected into AgentRuntime: the application owns them.

## Consequences

Configuration changes require a new config instance and a new AgentRuntime,
which prevents partially updated executor dependencies. The event exporter
provides a bounded, best-effort I/O path without silently changing synchronous
hooks or promising durable delivery. Events may be dropped on overflow or
shutdown timeout; counters expose the losses.
