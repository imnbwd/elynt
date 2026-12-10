# Extension Guide

## Add a tool

Decorate a sync or async function with @tool and pass it to Agent.tools. Function parameters must be keyword-compatible and should have type annotations. Elynt validates arguments against the generated Pydantic schema before invocation. Synchronous callables run in a worker thread; async callables run on the event loop.

For side-effecting tools, accept the optional trusted execution context as a keyword-only parameter. It is injected by Elynt and excluded from the model-visible argument schema:

    from elynt.tools import ToolExecutionContext, tool

    @tool
    async def create_ticket(
        title: str,
        *,
        tool_context: ToolExecutionContext,
    ) -> str:
        return await ticket_api.create(
            title=title,
            idempotency_key=tool_context.idempotency_key,
        )

The generated key is stable for one run-local invocation identity, using the step and call position as well as the provider's call ID. Reuse it for retries performed inside the same tool invocation. A later model-generated tool call has a different key even if the provider reuses the call ID. Direct ToolDispatcher users may pass a stable invocation_id; cross-call deduplication requires an application-level idempotency token enforced by the downstream service. Tool timeouts are reported as outcome-unknown, not as confirmed failures.

## Add a model provider

Implement ModelProvider or subclass BaseModelProvider. Normalize provider-specific responses into Message, ModelResponse, and ModelStreamEvent. Provider-specific SDK objects must not leak into the runtime. The stream contract is text delta events followed by one final response event. Providers that own resources should implement aclose(); BaseModelProvider supplies async context-manager support, and the application that injects a provider owns its lifetime.

## Add a skill

Create a directory under a configured skill root with a SKILL.md file. Optional front matter fields are name and description. Add the skill name to Agent.skills to load its instructions into context for that agent.

## Replace persistence

Implement MemoryStore or SessionStore and pass the adapter to AgentRuntime. The runtime does not require a specific database implementation.

## Add a skill source

Implement SkillSource.load(name) and pass it as skill_registry. This lets applications load skills from sources other than the local filesystem.

## Add observability

Subscribe a sync or async handler to EventBus, or register a handler for a specific event type in HookRegistry. Handlers should be fast and avoid blocking external I/O where possible.

## Configure a runtime safely

RuntimeConfig is a frozen dataclass imported from `elynt`, `elynt.runtime`,
or `elynt.runtime.config`. To change settings, use `dataclasses.replace`
to create a new config and construct a new AgentRuntime. Do not rebind the
runtime's model, stores, policies, event bus, hooks, or context builder after
construction: RunExecutor and AgentRuntime share the same bound dependencies.
The optional `compactor` can still be changed while the runtime is idle for
backward compatibility; changing it during an active run is rejected.

## Export events without blocking the Agent

EventBus and HookRegistry preserve synchronous order. For slow telemetry
sinks, subscribe an explicitly managed bounded exporter:

```python
from elynt.runtime import AsyncEventExporter, EventBus

bus = EventBus()

async def send_to_collector(event):
    await telemetry_client.send(event.model_dump(mode="json"))

async with AsyncEventExporter(
    send_to_collector,
    max_queue_size=128,
    overflow="drop_newest",
    shutdown_timeout=5.0,
) as exporter:
    bus.subscribe(exporter)
    # Create and execute AgentRuntime(event_bus=bus) here.
    # EventBus.publish(...) returns after queueing, without waiting for the sink.
    await exporter.flush()
    bus.unsubscribe(exporter)
```

One worker preserves FIFO order per exporter. Synchronous handlers execute in
a worker thread so blocking I/O cannot freeze the event loop. Python cannot
forcibly stop a synchronous handler already running in a thread, and an async
handler that ignores cancellation may remain in flight after the shutdown
deadline; the exporter reports this in a warning, does not wait indefinitely,
and does not accept further events after closing. Deep-copied events are isolated
from synchronous observers. Counters `delivered`, `failed`, and `dropped`
expose delivery outcomes. Overflow is explicitly best-effort (`drop_newest`
or `drop_oldest`), never unbounded. Shutdown cancels the worker after its
configured drain deadline. The application owns the exporter lifecycle and
must unsubscribe before closing it. Elynt does not provide durable telemetry
delivery or automatically close external provider instances.

## Memory retrieval and bounded candidates

SQLiteMemoryStore always limits candidate reads to `max_candidates`
(default 2000), regardless of the caller's `limit`. It searches within the
requested `scope`, prioritizes recent matching records to form a bounded
candidate pool, then delegates final ordering to its `MemoryRanker`. Returned
results are also capped at `max_candidates`. High-volume or exhaustive recall
should use a custom `MemoryStore` implementation instead.

`ModelProvider`, `MemoryStore`, and `SkillSource` are runtime-checkable
Protocols. `isinstance(adapter, Contract)` checks structural attribute presence
only, not argument compatibility or behavior. Static type checking and adapter
tests are still necessary.

## Recorder isolation

`RunRecorder` retains deep copies of recorded `RunEvent` objects and returns
deep copies from `events_for`. Mutating source or returned events cannot affect
the recorder's internal snapshots. It may retain full event payloads including
sensitive text, so production retention and access control remain the
application's responsibility.


## Compose tool middleware

Tool middleware is opt-in. Each async middleware receives an authorized
ToolCall, the trusted ToolExecutionContext, and a call_next(arguments) function.
The first middleware is outermost. The callback may run at most once, and only
replaces arguments for the already-authorized tool. The entire chain shares the
normal per-tool timeout and sanitized error handling.

~~~python
from elynt import AgentRuntime
from elynt.tools import ToolOutput

async def guard_large_writes(call, context, call_next):
    if call.name == "write_file" and len(call.arguments.get("text", "")) > 10000:
        return ToolOutput(
            content="Write rejected: too large.",
            is_error=True,
            metadata={"reason": "size_limit"},
        )
    return await call_next(call.arguments)

runtime = AgentRuntime(provider, tool_middlewares=[guard_large_writes])
~~~

Middleware is trusted application code. It should not log tool arguments or
secrets. A middleware may return ToolOutput to set explicit success/error
metadata, or any ordinary Python value for standard serialization.

## Use remote tools over MCP

MCP is optional. The Elynt core does not install or import the MCP Python SDK.
Install the optional extra with: pip install "elynt[mcp]"

The adapter uses the official MCP Python SDK v2 Client, supporting Streamable
HTTP and stdio transport. The host application owns the client lifecycle:

~~~python
from mcp import Client
from elynt import Agent, AgentRuntime
from elynt.mcp import load_mcp_tools

async with Client("http://localhost:8000/mcp") as client:
    remote_tools = await load_mcp_tools(client, namespace="workspace")
    agent = Agent(
        name="assistant",
        instructions="Use tools only when needed.",
        tools=remote_tools,
    )
    result = await AgentRuntime(provider).run(agent, "List available projects.")
~~~

Connect only to an approved, authenticated server. Keep the client connected
throughout runs. The loader supports paginated discovery with max_pages, max_tools and a
30-second overall timeout (configurable via timeout=). Names are prefixed by a
validated namespace, normalized for model function naming restrictions, and
limited to 64 characters including the namespace; oversized or colliding names
raise an error rather than being silently truncated.
Call load_mcp_tools again to refresh a changed remote tool catalog.

MCP JSON Schemas are passed through; remote validation is authoritative.
Remote is_error responses become Elynt tool errors, with diagnostics suppressed
to avoid leaking server secrets. Normal structured results are JSON, text
content is passed through, and non-text blocks are explicitly omitted until
Elynt has a multimodal tool channel. Existing output truncation applies.
The application owns SDK connection setup, shutdown and reconnection.
