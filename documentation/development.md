# Development

This guide records the local development workflow for the `gemini-cli-py`
package: environment setup, running the CLI, and the checks that must pass
before a change is committed.

## Prerequisites

- Python 3.11–3.13 (3.12 is the recommended development version)
- [uv](https://docs.astral.sh/uv/) for dependency management and command
  execution

The project uses a `src` layout. Run Python commands through `uv run` so the
package is resolved from the local environment instead of the repository root.

## Setup

Sync the environment and install the development dependencies:

```bash
uv sync --all-extras
```

Optionally, copy the environment template and fill in a local API key:

```bash
cp .env.example .env
```

`.env` is ignored by git and stays on your machine; `.env.example` is the
committed template. Never put a real key into `.env.example`.

## Project instructions

Optionally, copy the project-instruction template to add repository-specific
guidance:

```bash
cp GEMINI.md.example GEMINI.md
```

`GEMINI.md` is committed with the repository and loaded automatically on
startup, whereas the `.example` file is never loaded on its own. Project
instructions are treated as untrusted input: they can guide behavior but
cannot override security controls, credential handling, or approval
requirements.

## Run the CLI

```bash
uv run gemini-cli-py --version
uv run python -m gemini_cli --version
uv run python -m gemini_cli --help
```

Both entry points print the current package version prefixed with `v` (see
`__version__` in `src/gemini_cli/__init__.py`).

## Role prompt evaluation

Built-in roles are prompt-only and versioned in
`src/gemini_cli/config/roles.py`; model reasoning depth is controlled
separately through thinking levels. A lightweight evaluation harness lives in
`gemini_cli.evals.roles` and combines deterministic checks with optional rubric
judging by another model.

Start with a dry run. It prints the selected scenarios and planned call count,
never resolves credentials, and makes no network requests:

```bash
uv run python -m gemini_cli.evals.roles
uv run python -m gemini_cli.evals.roles --role code --model gemini-3.8-flash
```

Live model calls require an explicit `--live` flag, provider credentials, and
may incur costs; they are never part of CI or the test suite:

```bash
uv run python -m gemini_cli.evals.roles --live --role code \
  --model gemini-3.8-flash --trials 2
uv run python -m gemini_cli.evals.roles --live --role all \
  --model gemini-3.8-flash --judge-model gemini-3.5-flash --output json
```

Use `--prompt-version` to restrict scenarios to a role prompt version. Reports
include deterministic check results, optional judge verdicts, token usage, and
latency.

## MCP servers

MCP configuration is user-owned and lives in `~/.gemini-cli/mcp.toml` by
default. Manage it without an API key:

```bash
uv run gemini-cli-py mcp list
uv run gemini-cli-py mcp list --probe
uv run gemini-cli-py mcp add filesystem --command npx \
  --arg -y --arg @modelcontextprotocol/server-filesystem
uv run gemini-cli-py mcp test filesystem
uv run gemini-cli-py mcp remove filesystem
```

`GEMINI_MCP_CONFIG_PATH` selects a different file; project configuration cannot
set it. See [MCP](./mcp.md) for the file format, transports, approval mapping,
and security notes.

## Quality gates

Run these checks before committing:

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run mypy
uv run pytest --cov=gemini_cli --cov-report=term-missing --cov-fail-under=80
uvx pip-audit --progress-spinner off
```

## Continuous integration

GitHub Actions runs the same checks in `.github/workflows/ci.yml` for every
branch push (tag pushes are excluded) and for pull requests targeting `main`.
The `quality` job runs once per supported Python version (3.11, 3.12, 3.13):
it installs the locked dependency set, runs `pip-audit`, then Ruff lint, the
formatting check, mypy, and pytest with coverage. Coverage below 80% fails the
job.

Reproduce a CI run locally with the commands from
[Quality gates](#quality-gates). A failed audit, lint, format, type, or test
step blocks the workflow.

Merging into `main` triggers `.github/workflows/release.yml`, which reads the
version from `pyproject.toml`, checks whether that version already exists on
PyPI, and publishes it through trusted publishing only when it is new. Bump the
version before merging a release change. The PyPI project and its trusted
publisher must be configured before the first publication.

## Test layers

- `tests/unit/` is deterministic and requires no network access, credentials,
  Docker, or MCP servers.
- `tests/integration/test_agent_loop.py` and `test_mcp_agent.py` exercise the
  complete agent loop with fake models and an in-process MCP transport.
- `tests/integration/test_mcp_stdio.py` and `test_mcp_streamable_http.py`
  exercise real local MCP server processes and HTTP sessions.
- `tests/e2e/` drives the CLI with deterministic fakes. Tests that need real
  provider credentials are opt-in integration tests.

## Package import check

Every module in the package must be importable without credentials or
configuration. This is enforced by `tests/unit/test_imports.py`:

```bash
uv run pytest tests/unit/test_imports.py
```

The test parametrizes over every file under `src/gemini_cli/`, so a broken
module is reported by name.

## Project layout

The package is split into `cli`, `core`, `llm`, `tools`, `sandbox`, `auth`,
`config`, `mcp`, and `telemetry`. `core` has no dependency on `cli` or `tui`;
the import test enforces that boundary. See
[Architecture](./architecture.md) for the full layout and runtime flows.

## Logging

Application logs are written as JSON Lines to `~/.gemini-cli/logs/app.jsonl`.
Telemetry is optional and disabled by default; when enabled, events go to
`~/.gemini-cli/logs/telemetry.jsonl`. API keys, passwords, and tokens are
redacted before they reach console or file output. Details are in
[Architecture](./architecture.md).

## Troubleshooting

- `ModuleNotFoundError: gemini_cli` — run the command through `uv run`, or
  re-run `uv sync --all-extras`.
- `uv run pytest` exits with code 5 — no tests were collected; check that
  `testpaths` in `pyproject.toml` still points at the `tests` directory.
- `gemini-cli-py: command not found` — re-run `uv sync --all-extras` to
  install the console script.
- Docker sandbox reports that it is unavailable — make sure the Docker CLI is
  installed, the daemon is running, and the configured image is already
  present. The backend intentionally uses `--pull=never`, so it never downloads
  an image on its own.

## Related documentation

- [Architecture](./architecture.md) — package layout, runtime flows, and design
  decisions.
- [Tools and sandbox](./tools.md) — tool contract and built-in tool behavior.
- [MCP](./mcp.md) — server configuration, transports, commands, and security.
- [Implementation plan](./plan.md) — historical phase plan.
