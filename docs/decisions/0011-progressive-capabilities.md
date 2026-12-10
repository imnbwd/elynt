# ADR 0011: Progressive capabilities and artifacts

- Status: Accepted
- Date: 2026-11-28

Keep the declared Agent tool and skill lists as the host-owned allowlist.
Build a new active ToolRegistry for each run; discovery mutates only this registry.
The existing dispatcher is the sole tool execution path, including internal tools.
Dynamic matching is lexical and intentionally optional.

Artifacts are a middleware concern: successful oversized tool results can be
preserved before truncation. Store instances are bounded and run-local; no
cross-run artifact access or new required dependencies. Context reporting is
optional and reports counts only, with no new prompt payload retention.
