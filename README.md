# Elynt

**A lightweight, extensible, embeddable agent runtime for Python.**

Build resource-aware, observable AI agents with explicit execution boundaries—without adopting a heavyweight orchestration stack or a hosted platform.

Elynt combines a small async execution core with dynamic tools and skills, scoped memory, context management, execution budgets, and application-defined outcome verification. Your application stays in control of its models, data, infrastructure, and business logic.

[![CI](https://github.com/imnbwd/elynt/actions/workflows/ci.yml/badge.svg)](https://github.com/imnbwd/elynt/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)](https://github.com/imnbwd/elynt/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
![Status: Alpha](https://img.shields.io/badge/Status-Alpha-orange)

> **Project status:** Early development (`0.1.0a1`). APIs may change before a stable release. Consult the CI status, [roadmap](docs/roadmap.md), and [limitations](#scope-and-limitations) before adopting Elynt in production.

[Quick start](#quick-start) · [Features](#key-features) · [Architecture](#architecture) · [Usage](#usage) · [Benchmarks](#benchmarks) · [Documentation](#documentation)

## Why Elynt?

- **Small core, open boundaries.** A single-agent loop, Pydantic models, async interfaces, and replaceable components. The only required third-party dependency is Pydantic.
- **Resource-aware execution.** Opt-in model-attempt, token, and estimated-cost budgets; selective tool schemas; bounded context and large-result references.
- **Explicit reliability.** Typed tool arguments, authorization, bounded retries, interruption handling, scoped sessions, and application-defined final-outcome checks.
- **Observable by design.** Streaming lifecycle events, separate model and summary usage, context reports, and persisted run inspection.
- **Application ownership.** Choose your model provider, storage, tools, policies, and business rules. No prescribed UI, server, workflow engine, or deployment platform.

## Key features

| Area | Capabilities |
| --- | --- |
| **Runtime** | Async single-agent loop, streaming, lifecycle hooks, provider protocol, OpenAI-compatible integration |
| **Tools & skills** | Typed sync/async tools, dynamic discovery, progressive skill loading, bounded text resource reads, MCP, middleware |
| **Context & memory** | Scoped lexical memory retrieval, whole-turn trimming, category limits, optional incremental summarization, context reports |
| **Resource management** | Run budgets, bounded tool results, paged run-local artifacts, optional file-backed artifact storage |
| **Execution reliability** | Authorization, timeouts, transient provider retries, structured output, outcome verification, atomic session run claims, explicit interruption repair |
| **Observability** | Run metrics, optional USD estimates, event timelines, scoped run listing and inspection, synthetic offline benchmarks |

## Quick start

### Try Elynt without an API key

The complete offline example exercises the actual agent loop, tool dispatcher, filesystem skill, scoped memory, session reuse, and typed final output:

~~~bash
git clone https://github.com/imnbwd/elynt.git
cd elynt
python -m pip install -e .
python examples/structured_release_agent.py
~~~

It uses a deterministic provider and simulated release data, not a live LLM or CI service.

### Build your first agent

Install the optional provider adapter from the checkout:

~~~bash
python -m pip install -e ".[openai]"
export OPENAI_API_KEY="your-api-key"
~~~

On PowerShell, use `$env:OPENAI_API_KEY = "your-api-key"`.

~~~python
import asyncio
import os

from elynt import Agent, AgentRuntime, OpenAICompatibleProvider, tool


@tool
def multiply(left: int, right: int) -> int:
    """Multiply two integers."""
    return left * right


async def main() -> None:
    async with OpenAICompatibleProvider(
        model="gpt-4o-mini",
        api_key=os.environ["OPENAI_API_KEY"],
    ) as provider:
        runtime = AgentRuntime(model=provider)
        agent = Agent(
            name="calculator",
            instructions="Use the tool for multiplication. Be concise.",
            tools=[multiply],
        )
        result = await runtime.run(agent, "What is 23 multiplied by 19?")
        print(result.output)
        print(result.metrics)


if __name__ == "__main__":
    asyncio.run(main())
~~~

The model decides when to request a tool. Elynt validates, authorizes, dispatches, and returns tool results to the model until it produces a final response or reaches an execution boundary. Live calls may incur provider charges.

## Installation

**Requirements:** Python 3.12 or newer and Pydantic 2.

From the repository root:

~~~bash
python -m pip install -e .
python -m pip install -e ".[openai,sqlite,mcp]"
~~~

If a distribution is published to your configured package index, the same extras can be selected using `pip install "elynt[openai,sqlite]"`. A package-index release is not required for source installation.

| Extra | Purpose |
| --- | --- |
| Core (none) | Custom model providers, tools, skills, in-memory stores and offline examples |
| `openai` | OpenAI Python SDK for compatible Chat Completions endpoints |
| `sqlite` | Durable session, memory and summary storage using aiosqlite |
| `mcp` | Optional MCP SDK integration |
| `dev` | pytest, pytest-asyncio, Ruff and Pyright |

Optional adapters do not become mandatory dependencies of the core runtime.

## Architecture

~~~mermaid
flowchart TD
    App["Your application"] --> Runtime["AgentRuntime"]
    Runtime --> Loop["Agent execution loop"]
    Loop --> Context["Context builder and limits"]
    Context --> Model["Model executor"]
    Model --> Decision{"Tool calls?"}
    Decision -->|Yes| Tools["Authorization and tool dispatch"]
    Tools --> Loop
    Decision -->|No| Verify["Output validation / optional verifier"]
    Verify --> Result["RunResult"]
    Budget["Execution budget"] -.-> Model
    Budget -.-> Loop
    Runtime -.-> Stores["Session, memory and skill sources"]
    Tools -.-> Artifacts["Optional artifact store"]
    Model -.-> Provider["Model provider"]
    Loop -.-> Events["Events and metrics"]
    Runtime -.-> Inspection["Read-only run inspection"]
~~~

Elynt uses composition rather than a mandatory inheritance hierarchy. The runtime builds context, requests a model response, executes authorized tools sequentially, and feeds results back into the loop. `run()`, `run_outcome()` and `run_stream()` use the same execution path.

The main abstractions are:

| Abstraction | Responsibility |
| --- | --- |
| `Agent` | Instructions, available tools and skills, memory flag, output type and verifier |
| `AgentRuntime` | Compose dependencies and coordinate execution |
| `ModelProvider` | Async model request and response contract |
| `SessionStore` / `MemoryStore` | Conversation and execution records / explicitly saved reference data |
| `SkillSource` | Reusable instructions and optional resource loading |
| `ExecutionPolicy` / middleware | Tool authorization and application-specific extensions |
| `ArtifactStore` | Optional bounded storage of large tool outputs within a run |

See [architecture](docs/architecture.md), [core concepts](docs/concepts.md), and [extension interfaces](docs/interfaces.md) for detailed contracts.

## Usage

The following snippets are composable examples. Unless otherwise shown, `provider`, `runtime`, `agent`, and application tools refer to objects created by your application. Async snippets run inside an async function.

### Execution budgets and context

Configure resource controls when a task must stay within defined execution boundaries:

~~~python
from elynt import Agent, AgentRuntime, RuntimeConfig
from elynt.runtime import BudgetProgress, ContextLimits, ExecutionBudget

runtime = AgentRuntime(
    model=provider,
    config=RuntimeConfig(
        max_context_tokens=16_384,
        max_tokens=1_024,
        budget=ExecutionBudget(
            max_model_calls=8,
            max_total_tokens=30_000,
            max_tool_calls=12,
        ),
        context_limits=ContextLimits(
            history_tokens=6_000,
            tool_schema_tokens=3_000,
        ),
        memory_token_budget=2_000,
        artifact_max_chars=1_000_000,
        report_context=True,
    ),
)
agent = Agent(
    name="researcher",
    instructions="Research the question using relevant tools.",
    tools=tools,
    dynamic_tools=True,
)

outcome = await runtime.run_outcome(agent, "Review the supplied records.")
if isinstance(outcome, BudgetProgress):
    print(outcome.reason, outcome.run_id, outcome.metrics)
else:
    print(outcome.output)
    print(outcome.context_report)
~~~

- Runtime budgets may be tightened for individual runs. Main-model attempts, retries and budget-aware summary calls share the configured limits.
- Context limits are estimated token caps for system instructions, tool schemas, history and the current turn. Memory has an independent retrieval cap. Old turns may be removed from the request without deleting persisted history.
- Optional `ModelContextSummarizer` compacts older turns into checkpoints. Custom token estimators and summary stores can be injected.
- `run()` raises budget errors; `run_outcome()` can return an explicit incomplete progress record instead. It does not fabricate a partial answer or suppress unrelated failures.

Token and cost estimates are not guaranteed billing limits. A cost budget requires configured rates and known usage; the provider may exceed an estimate or report incomplete usage. See [intelligent runtime](docs/intelligent-runtime.md) and [observability](docs/observability.md).

### Dynamic tools and skills

Ordinary agents expose the tools and skills you declare. Enable progressive discovery when the catalog is large:

~~~python
from elynt import Agent, AgentRuntime, SkillRegistry

runtime = AgentRuntime(
    model=provider,
    skill_registry=SkillRegistry(["./skills"]),
)

agent = Agent(
    name="researcher",
    instructions="Find relevant capabilities and verify claims.",
    tools=tools,
    skills=["research"],
    dynamic_tools=True,
    dynamic_skills=True,
)
~~~

Elynt uses lexical matching to select an initial set of tool schemas. Its internal discovery tool can activate additional tools from the declared catalog. Dynamic skills expose metadata first and load instructions on demand.

A filesystem skill is a directory containing `SKILL.md`:

~~~text
skills/
  research/
    SKILL.md
    references/
      checklist.md
~~~

~~~markdown
---
name: research
description: Review evidence and assess claims
---

Verify claims, identify assumptions, and cite sources.
~~~

The skill registry supports content revision fingerprints and bounded UTF-8 resource reads. Skill scripts are not automatically executed. Dynamic discovery never expands the application's declared allowlist, and all tool invocations remain subject to the configured execution policy.

See [intelligent runtime](docs/intelligent-runtime.md) and [extension guide](docs/extension-guide.md).

### Sessions and memory

Continue a conversation using the previous session identifier:

~~~python
scope = "tenant-1:user-42"  # Derived from authenticated application identity.

first = await runtime.run(
    agent, "My project is called Atlas.", owner_scope=scope
)
second = await runtime.run(
    agent,
    "What is my project called?",
    session_id=first.session_id,
    owner_scope=scope,
)
print(second.output)
~~~

This example assumes an agent without memory enabled. For persistent storage, install `.[sqlite]`:

~~~python
from elynt.memory import SQLiteMemoryStore
from elynt.sessions import SQLiteSessionStore

runtime = AgentRuntime(
    model=provider,
    session_store=SQLiteSessionStore("data/elynt.db"),
    memory_store=SQLiteMemoryStore("data/elynt.db"),
)
~~~

Long-term memory is explicit and separate from session history:

~~~python
await runtime.remember("The project uses Python.", scope=scope)

agent = Agent(
    name="project-assistant",
    instructions="Use relevant project context.",
    memory=True,
)
result = await runtime.run(
    agent,
    "Which language does the project use?",
    owner_scope=scope,
    memory_scope=scope,
)
~~~

Built-in memory retrieval is lexical, not vector search. Elynt does not automatically extract memories from conversations. Reusing a session requires matching its trusted owner and memory scopes.

Built-in session stores atomically reject overlapping active runs. SQLite coordinates claims across database connections. Abandoned records require explicit recovery; multi-worker recovery still requires external exclusive coordination. This is not a general distributed lock or lease service.

### Large tool results

Enable bounded artifact storage to retain oversized successful tool results and expose references for paged reading within the same run:

~~~python
from elynt.runtime.artifacts import FileArtifactStore

runtime = AgentRuntime(
    model=provider,
    config=RuntimeConfig(
        max_tool_output_chars=12_000,
        artifact_max_chars=1_000_000,
    ),
    artifact_store_factory=lambda capacity: FileArtifactStore(capacity),
)
~~~

In-memory storage is the default when artifacts are enabled. The optional file store uses temporary local files, cleaned up on normal completion and handled interruption. References expire at run end; process crashes may leave temporary files. When capacity is exhausted, ordinary tool-result truncation applies.

### Structured output and outcome verification

Validate the shape of an answer with Pydantic, then optionally apply application-specific acceptance rules:

~~~python
from pydantic import BaseModel

from elynt import Agent
from elynt.core.models import RunContext, RunResult


class Report(BaseModel):
    summary: str
    findings: list[str]


async def verify(result: RunResult, context: RunContext) -> bool:
    report = result.structured_output
    return isinstance(report, Report) and bool(report.findings)


agent = Agent(
    name="reviewer",
    instructions="Review the evidence and provide a report.",
    output_type=Report,
    verifier=verify,
)
result = await runtime.run(agent, "Review this sample.")
print(result.structured_output)
~~~

Schema validation and outcome verification are distinct. The example checks that at least one finding exists; it does not establish factual accuracy. A rejected result fails the run rather than triggering an implicit correction loop. The raw JSON is available in `result.output`; the live typed instance is not persisted.

### Streaming and run inspection

Stream text and lifecycle events:

~~~python
async for event in runtime.run_stream(agent, "Explain agent runtimes."):
    if event.type == "text_delta":
        print(event.data["delta"], end="", flush=True)
    elif event.type == "run.completed" and event.result is not None:
        print(event.result.run_id)
~~~

Structured-output and verifier-enabled runs suppress unvalidated text deltas. Persisted lifecycle events omit transient deltas.

Inspect an existing run without invoking models or tools:

~~~python
runs = await runtime.list_runs(
    session_id, owner_scope=scope, memory_scope=scope
)
if runs:
    page = await runtime.inspect_run(
        runs[0].run_id,
        owner_scope=scope,
        memory_scope=scope,
        limit=50,
    )
    print(page.run.status)
    for event in page.events:
        print(event.type, event.timestamp)
    print(page.next_offset)
~~~

Supply the same trusted scopes used to create the session (or omit both for an unscoped session). Final output is omitted from inspection by default; event metadata may still be sensitive. Pagination and an optional read-side protocol support both built-in stores and custom implementations.

Run metrics include model attempts, retries, tool counts, duration, separate main-model and summary token usage, and optional cost estimates based on application-provided rates. Unknown costs are not treated as zero.

See [observability](docs/observability.md).

### Provider and MCP integrations

The optional OpenAI-compatible adapter accepts a custom endpoint:

~~~python
provider = OpenAICompatibleProvider(
    model="your-model",
    api_key="your-api-key",
    base_url="https://your-compatible-endpoint/v1",
    include_stream_usage=False,
)
~~~

In real applications, obtain credentials from environment variables or a secret manager. Endpoint support for tools, JSON, streaming and usage reporting varies. Other providers can implement the async `ModelProvider` contract.

MCP integration is optional (`.[mcp]`). The application owns and authenticates its connection:

~~~python
from mcp import Client
from elynt.mcp import load_mcp_tools

async with Client("http://localhost:8000/mcp") as client:
    remote_tools = await load_mcp_tools(client, namespace="workspace")
    agent = Agent(
        name="workspace-assistant",
        instructions="Use approved workspace tools when useful.",
        tools=remote_tools,
    )
    result = await AgentRuntime(model=provider).run(
        agent, "List available projects."
    )
~~~

MCP and local tools use the same policy, middleware, timeout and output boundaries. See the [extension guide](docs/extension-guide.md).

## Examples

| Example | Demonstrates |
| --- | --- |
| [Complete release review](examples/structured_release_agent.py) | Offline-first tool, skill, memory, session and typed-output example; optional `--live` mode |
| [Basic agent](examples/basic_agent.py) | Minimal model and runtime setup |
| [Tool calling](examples/tool_calling.py) | Typed Python functions |
| [Memory](examples/memory_agent.py) | Explicit scoped memory with SQLite |
| [Skills](examples/skill_agent.py) | Filesystem skill loading |

To run the complete example with a real model, install `.[openai]`, set `OPENAI_API_KEY`, and run:

~~~bash
python examples/structured_release_agent.py --live
~~~

Optionally configure `ELYNT_MODEL` and `OPENAI_BASE_URL`. Live examples read `OPENAI_API_KEY` from the environment; never commit credentials.

## Benchmarks

The [offline benchmark suite](benchmarks/run.py) exercises five scenarios across seven variants, without a model API key:

~~~bash
uv run python -m benchmarks.run
~~~

| Scenario | What it checks |
| --- | --- |
| Tool selection | Static vs. dynamic exposure of 100 tool schemas |
| Long history | Capped vs. uncapped context with original history retained |
| Artifact read | Retrieval of a page from a large tool result |
| Budget stop | Explicit termination at the provider-attempt limit |
| Tool failure | Unknown outcomes and sanitized errors |

The suite reports outcome checks, estimated tokens, model/tool counts, tool errors and median elapsed time. Its providers are scripted; token figures are heuristic estimates, not actual billing or live-model accuracy. No comparative performance claim against other frameworks is made.

## Scope and limitations

Elynt is a library for single-agent execution, not an application framework. The following are not built-in capabilities today:

- Workflow graphs, multi-agent delegation and subagents.
- Automatic memory extraction, experience learning or first-party vector retrieval.
- Full execution checkpoint/resume, offline replay or a general distributed lease service.
- Resumable human approval workflows or an approval UI. `REQUIRE_APPROVAL` blocks tool execution with a structured error.
- A sandbox for untrusted code, a hosted agent service or a web UI.
- Automatic provider pricing, a first-party OpenTelemetry exporter or guaranteed cost ceilings.

**Security:** The default policy allows registered tools. Expose only trusted capabilities, enforce application authorization, and treat model output and retrieved data as untrusted. Middleware-modified tool arguments are re-authorized. Timeouts and errors do not prove external effects were rolled back; tools are never automatically retried by the runtime. Verify external state before retrying side-effecting operations. Read [security boundaries](docs/security.md) before deployment.

## Documentation

| Guide | Contents |
| --- | --- |
| [Core concepts](docs/concepts.md) | Vocabulary and mental model |
| [Architecture](docs/architecture.md) | Runtime flow and module boundaries |
| [Extension interfaces](docs/interfaces.md) | Provider, storage, tool and event contracts |
| [Extension guide](docs/extension-guide.md) | Adapters, middleware, idempotency and MCP |
| [Intelligent runtime](docs/intelligent-runtime.md) | Budgets, context limits, discovery, artifacts and verification |
| [Observability](docs/observability.md) | Usage, costs, metrics and run inspection |
| [Security](docs/security.md) | Authorization, isolation, recovery and trust boundaries |
| [Data model](docs/data-model.md) | Domain and persistence entities |
| [Roadmap](docs/roadmap.md) | Implemented capabilities and deferred work |
| [Architecture decisions](docs/decisions/) | Design rationale |

## Development

The CLI provides local version and skill inspection:

~~~bash
elynt --version
elynt skills list --dir ./examples/skills
~~~

For development, run the following from the repository root:

~~~bash
uv sync --extra sqlite --extra openai --extra dev
uv run pytest
uv run ruff check .
uv run pyright src
uv build
uv run python -m benchmarks.run
~~~

For optional MCP integration checks:

~~~bash
uv sync --extra dev --extra mcp
uv run pytest tests/integration/test_mcp_sdk.py
~~~

CI is configured for Python 3.12 and 3.13, including tests, linting, typing, builds, a core-only installation check, and optional MCP integration checks. Refer to the actual workflow status for verification.

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), and [SECURITY.md](SECURITY.md) for development conventions, review expectations and private vulnerability reporting.

## License

Elynt is released under the [MIT License](LICENSE).
