# Core Concepts

- Agent: declarative instructions and application capabilities for one agent.
- Run: one execution of an agent request, bounded by runtime limits.
- Session: persistent conversation scope that can contain multiple runs.
- Message: normalized model/user/tool conversation item.
- Tool: a callable capability exposed to the model through a JSON Schema.
- Skill: filesystem-backed procedural instructions loaded when configured.
- Memory: explicit long-lived facts retrievable for later runs.
- Context: messages assembled for one model request; it is not the same as full session history.
- Budget: optional run-local limits on model attempts, tokens, estimated cost, and tool calls.
- Policy: application-owned authorization decision for each tool call.
- Artifact: a bounded, run-local reference to an oversized tool result.
- Summary checkpoint: an optional cumulative conversation summary covering older persisted turns.
- Verifier: an optional application callback that accepts or rejects the final result.
- RunEvent: an observable lifecycle event emitted during execution.

A Session may contain many Runs. A Run may contain multiple model turns and tool calls. Session history is persisted independently from the context window sent to a model. Application instructions and declared skills are trusted configuration; model output, retrieved memory, tool results, and MCP content are untrusted reference data.
