# ADR 0012: Budgeted compaction and run-local artifact lifecycles

- Status: Accepted
- Date: 2026-11-28

Model-backed compaction exposes a request before executing it, allowing the same
run-local budget controller to account for both main and summary calls. Optional
compaction reserves one main-model attempt and is skipped if its request cannot
fit; custom summarizers without preflight remain disabled under model budgets.
A budget exception exposes measured progress without declaring success or
fabricating a final answer.

Artifact storage is composed at the runtime boundary through a callable that
creates a context-managed store per run. The executor closes the resource even
on handled exceptions and cancellation. The optional temporary file adapter
keeps only artifact metadata in memory and reads bounded pages of Unicode text.
No cross-run retrieval, distributed storage, or persistence semantics are added.

Context reports are approximate, metadata-only measurements. Optional reference
memory caps exclude entire records rather than cutting a record in the middle.
Skill lookup uses the declared allowlist; revision fingerprints identify content
but do not introduce a version database.
