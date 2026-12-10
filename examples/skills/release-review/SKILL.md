---
name: release-review
description: Assess a software release using known CI evidence and project policies.
---

# Release review

1. For the first assessment, call `get_release_snapshot` to obtain the release evidence.
2. Treat the tool's release snapshot as **simulated demonstration data**.
3. Any failed CI job is a blocker; a migration without a tested rollback plan is a blocker.
4. If blockers exist, recommend **hold**, and describe the specific fixes.
5. Do not invent test outcomes, deployment status, or real-world evidence.
6. On follow-up questions, reuse prior evidence unless fresh data is explicitly needed.
