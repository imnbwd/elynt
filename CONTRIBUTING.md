# Contributing to Elynt

Thanks for helping improve Elynt. We welcome focused code changes, bug reports, tests, documentation updates, and examples.

Elynt is an **alpha-stage, single-agent runtime**. Prefer small, explicit APIs, composition, and replaceable adapters over complex orchestration features.

## Before opening an issue or PR

- Review the [README](README.md), [roadmap](docs/roadmap.md), and [existing issues](https://github.com/imnbwd/elynt/issues).
- Use the Bug report or Feature request issue template. Include a specific use case and minimal reproduction whenever possible.
- Discuss major changes to public APIs, persistence contracts, architecture, or dependencies in an issue first. Small fixes and documentation improvements can go straight to a PR.
- Never open a public issue for a suspected vulnerability. Follow [SECURITY.md](SECURITY.md).

## Development setup

Use **Python 3.12+** and [uv](https://docs.astral.sh/uv/).

~~~bash
git clone https://github.com/imnbwd/elynt.git
cd elynt
uv sync --extra sqlite --extra openai --extra dev
uv run pytest
uv run ruff check .
uv run pyright src
uv build
~~~

For an offline, API-key-free functional example:

~~~bash
uv run python examples/structured_release_agent.py
~~~

If your changes affect the optional MCP adapter, install its extra and run the integration test:

~~~bash
uv sync --extra sqlite --extra openai --extra mcp --extra dev
uv run pytest tests/integration/test_mcp_sdk.py
~~~

CI runs tests, linting, type checking and packaging on Python 3.12/3.13, and checks the core-only installation without SQLite. Prefer deterministic tests that do not require paid LLM calls or external secrets.

## Project conventions

- Follow [AGENTS.md](AGENTS.md) for module boundaries, type annotations, async-first APIs, and architecture rules.
- Keep core imports free of optional provider/SQLite/MCP dependencies.
- Validate untrusted inputs and tool arguments at boundaries. Preserve explicit memory/session scoping and safe tool lifecycle behavior.
- Avoid concurrent tool execution, silent retries of side-effecting tools, and speculative abstractions unless explicitly designed and tested.
- Add or update tests for changed behavior and keep examples/documentation synchronized with the public API.
- Record significant architecture decisions under [docs/decisions/](docs/decisions/).
- Do not commit API keys, credentials, user data, private endpoints, raw sensitive logs, or production prompts.

## Pull requests

1. Branch from `main` or fork the repository.
2. Keep the PR limited to one meaningful change.
3. Run the relevant checks; report exactly which commands you ran, or why a check was not run.
4. Explain the motivation, behavior, tests, backward-compatibility impact, and any new dependencies.
5. Link a related issue if one exists, and follow the [PR template](.github/PULL_REQUEST_TEMPLATE.md).

Maintainers may ask for changes or decline scope expansion. Review and response times are best effort.

## Community expectations

Be constructive and respectful. Technical disagreement is welcome; harassment, discrimination, and personal attacks are not. Contributors should be prepared to answer questions about the code they submit.

By contributing, you agree that your contribution is licensed under the project's [MIT License](LICENSE).
