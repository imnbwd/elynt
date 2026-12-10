# Intelligent runtime

All additions are opt-in; existing Agent and Runtime APIs keep their defaults.

~~~python
from decimal import Decimal

from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.runtime.budget import ExecutionBudget

runtime = AgentRuntime(
    provider,
    config=RuntimeConfig(
        budget=ExecutionBudget(max_model_calls=8, max_total_tokens=30_000),
        report_context=True,
        artifact_max_chars=1_000_000,
    ),
)
agent = Agent("research", "Research the question.", tools=tools, dynamic_tools=True)
result = await runtime.run(agent, "Find the relevant records.")
print(result.context_report)
~~~

- Budgets limit provider attempts (including retries), known tokens and estimated
  cost. A cost budget requires a configured calculator with matching rates.
  Unknown required usage/cost stops execution. The built-in model summarizer
  uses the same preflight budget and accounts for its usage and attempts. Optional
  compaction is skipped if budget preflight rejects it, or if a custom summarizer
  cannot expose a preflight request. Errors retain metrics; partial results are
  not marked successful. Catch BudgetExceededError and inspect its progress
  (run/session identifiers and measured metrics) to retrieve the authorized
  session transcript. Alternatively, await runtime.run_outcome(...) to receive
  a RunResult or BudgetProgress explicitly. Other failures propagate. The runtime
  does not invent or validate a partial answer.
- A verifier is an async application callable accepting (RunResult, RunContext)
  and returning True only when the result is accepted.
- Context reports contain role-level token estimates and counts rather than raw prompts.
  Set memory_token_budget to constrain the complete reference-memory payload.
  An application may supply its own ContextBuilder or TokenEstimator.
  RuntimeConfig(context_limits=ContextLimits(...)) optionally caps fixed system
  instructions, tool schemas, previous history and the active turn independently.
  Oversized optional history is removed in complete turns; fixed inputs and
  active tool chains fail explicitly rather than being silently cut. These are
  estimated caps, not an automatic optimizer or guaranteed provider token counts.
- Dynamic tools use lexical matching over the declared tool catalog, with
  elynt_find_tools to expand the active registry during a run. Register only
  tools whose names and descriptions the caller may see. All invocations,
  including internal discovery tools, still pass the configured policy.
- Dynamic skills expose declared names and descriptions when discovery is supported,
  and load instructions through elynt_load_skill. Loaded content is tool-result data,
  not system authority. Filesystem skills can read bounded UTF-8 resources through
  elynt_read_skill_resource (references/scripts/assets); scripts are never executed.
  The elynt_find_skills tool performs lexical metadata search within declared
  skills; filesystem skill revisions are SHA-256 fingerprints of SKILL.md text.
  Configure trusted filesystem roots and do not permit untrusted local modifications.
- Artifact storage is run-local and bounded by character capacity. The default
  is in-memory; use artifact_store_factory=lambda capacity: FileArtifactStore(capacity)
  (from elynt.runtime.artifacts) for temporary local files. Files are cleaned up
  on normal completion and handled failures/cancellation, not on abrupt process
  termination. References expire when the run ends. Oversized results exceeding
  capacity fall back to existing truncation. The reader tool is authorized as usual.
  Use trusted local storage; synchronous file operations are bounded but not
  guaranteed to be interruptible by an async deadline.
- Offline benchmark: python -m benchmarks.run. Five scenarios and seven variants
  exercise static/dynamic tools, long history, artifact paging, budget exhaustion,
  and unknown tool outcomes. Each has an explicit success check; repeated runs
  report median execution duration. Synthetic usage is estimated, not billing data.
  These tests do not establish live-model quality or competitor superiority.

Remaining refinements: persistent skill version history/rollback, optional
application-defined verified partial answers, and live-model comparisons. Category caps
are explicit, not automatically redistributed. Durable cross-run artifacts are outside the temporary
file adapter's scope.
