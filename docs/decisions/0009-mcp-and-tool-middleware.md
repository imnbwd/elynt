# ADR 0009: Optional MCP adapter and tool middleware

- Status: Accepted
- Date: 2026-11-20

## Context

Applications need to reuse remote MCP tools and customize tool invocation
without a separate agent execution engine. A dependency on the full MCP SDK
in the core would make simple installs unnecessarily heavy. Middleware must
not bypass authorization or accidentally replay non-idempotent operations.

## Decision

- Keep MCP optional through the elynt[mcp] extra; Elynt MCP integration uses
  a small structural protocol, not mandatory SDK imports.
- The host creates and owns the connected official MCP v2 Client, supporting
  stdio and Streamable HTTP. Elynt snapshots remote tool definitions into
  ordinary Tool objects.
- Discover tools with bounded pagination, validated namespaces, collision
  detection, a 64-character local name cap and a finite overall timeout,
  including waits on unresponsive servers.
- Forward the MCP JSON Schema unchanged and convert outputs into ToolOutput;
  existing ToolDispatcher limits, policy and timeouts still apply.
- Treat MCP is_error as a failure. Do not leak remote error diagnostics to
  the model. Omit non-text data from the text-only channel.
- ToolMiddleware composes opt-in async wrappers after authorization, inside
  the existing execution timeout and error boundary.
- A middleware may invoke its one-call continuation at most once and cannot
  redirect the authorization target to a different tool.
- Do not add a general plugin framework, MCP resource browser, workflow
  engine, auto-retry or connection manager.

## Consequences

Existing tools work unchanged; SDK dependencies stay optional. The application
owns connection lifecycle, reconnects, and tool permissions. Remote errors
and timeouts are conservative about side effects. Automatic exactly-once
execution is not promised.
