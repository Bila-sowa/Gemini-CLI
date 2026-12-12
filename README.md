<div align="center">
  <img src="./public/Banner.png" alt="Gemini CLI" width="1000">

  <h1>Gemini CLI</h1>

  <p><strong>A Gemini-first command-line agent for everyday work.</strong></p>

  <p>
    <a href="#about">About</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#highlights">Highlights</a> ·
    <a href="#demo">Demo</a> ·
    <a href="./documentation/architecture.md">Architecture</a> ·
    <a href="#license">License</a>
  </p>
</div>

> [!NOTE]
> **Project status:** The core agent runtime, terminal UI, and MCP integration
> are implemented (phases 0–9). RAG is planned, and the package is not yet
> published on PyPI. The screenshots below are interface concepts; visuals and
> commands may change as implementation progresses.

## About

Gemini CLI is an early-stage, Gemini-powered command-line agent designed to be
a flexible daily companion for coding, research, writing, analysis,
automation, and project work. Its goal is to bring model interaction, local
tools, project context, and external integrations into one focused terminal
workflow.

Instead of acting only as a chat client, Gemini CLI is designed around an
agent loop: understand the task, choose an action, use an approved tool,
observe the result, and continue until the task is complete. The same core is
intended to support both an interactive terminal interface and script-friendly
one-shot commands.

The proposed modular architecture is documented in
[Gemini Agent Architecture](./documentation/architecture.md).

### Why it was created

Gemini CLI was started for two reasons:

1. **To complement existing tools.** Coding-focused assistants such as Claude
   Code are excellent at software workflows. This project explores a broader
   daily assistant that can also support research, writing, project knowledge,
   web tasks, and custom integrations without leaving the terminal.
2. **To learn by building.** The project is a practical environment for
   studying LLM agents, tool calling, streaming, context management, MCP,
   retrieval, authentication, sandboxing, and production-oriented Python
   architecture.

It is not intended to replace every specialized tool. The aim is to provide a
single, extensible workspace that connects them when a task benefits from an
AI agent.

### What makes it different

The intended distinction is the combination of product focus and architecture:

- **Built for daily work, not one narrow workflow.** Coding, research,
  analysis, creative work, and automation share the same interface.
- **Gemini-first model experience.** Model selection, usage information,
  bounded retries, and controlled model fallback are treated as first-class
  concerns.
- **Automatic provider detection.** `login` identifies the provider from the
  key (Google for `AIza…`, OpenRouter for `sk-or-…`) and probes the registered
  endpoints when the prefix is unfamiliar, so `BASE_URL` is optional. Each
  provider declares its wire protocol: Google uses the Gemini API and
  OpenRouter uses its OpenAI-compatible Chat Completions API. `--provider`
  overrides detection, and `GEMINI_BASE_URL` remains available for custom
  Gemini gateways. Opening `/model` discovers models from the active endpoint,
  keeps only Gemini/Gemma tool-capable text entries, enriches built-in metadata
  with what the provider reports, and registers additional Gemini/Gemma models
  so they can be selected. The menu shows the provider name, context windows,
  and a summary of reported versus usable entries. `providers list` and
  `providers detect` expose the same information from the command line.
  OpenRouter reasoning is streamed into the UI as thoughts.
- **Interactive and scriptable.** A rich terminal conversation and a
  non-interactive command use the same agent runtime.
- **Role-based assistance.** Users can switch between focused profiles such
  as Basic, Code, Creator, Analyser, and Poet. Legacy models also apply the
  selected role's temperature, top-p, and top-k weights.
- **Explicit thinking control.** `/thinking`, `--thinking`, and
  `GEMINI_THINKING_LEVEL` select auto, minimal, low, medium, or high reasoning
  depth for models that support it. Gemini-native providers use
  `ThinkingConfig`; OpenAI-compatible providers send `reasoning_effort`.
- **One tool system.** Built-in capabilities and tools discovered through MCP
  are exposed through a common validated registry.
- **Safety at the execution boundary.** Sensitive actions are designed to use
  explicit approval, restricted paths, timeouts, and replaceable sandbox
  backends.
- **Project-aware behavior.** Repository instructions such as `GEMINI.md` and
  `AGENTS.md` can guide the agent without overriding security controls.
- **Transparent, learning-friendly design.** Components are separated so the
  agent loop, model adapter, tools, security layer, and UI can be understood
  and tested independently.

## Quick Start

Requires Python 3.11+.

For local work:

```bash
uv sync --all-extras
uv run gemini-cli-py login
uv run gemini-cli-py chat
```

For a single non-interactive request:

```bash
uv run gemini-cli-py run "Summarize this repository"
uv run gemini-cli-py run "Design the migration plan" --thinking high
```

Inspect providers without storing a key:

```bash
uv run gemini-cli-py providers list
uv run gemini-cli-py providers detect --api-key "sk-or-…"
```

Configure an MCP server:

```bash
uv run gemini-cli-py mcp add filesystem --command npx \
  --arg -y --arg @modelcontextprotocol/server-filesystem
uv run gemini-cli-py mcp list --probe
```

Copy `.env.example` to `.env` for local configuration, and
`GEMINI.md.example` to `GEMINI.md` for project-specific instructions.

### Without uv

After the package is published on PyPI:

```bash
pipx install gemini-cli-py
gemini-cli-py chat
```

From a local checkout:

```bash
python -m venv .venv
source .venv/bin/activate
pip install .
gemini-cli-py chat
```

`python -m gemini_cli chat` also works once the package is installed.

## Highlights

- **One agent, two interfaces.** A full-screen Textual TUI with streaming
  Markdown and one-shot `run` share the same runtime, reasoning, and tool
  activity.
- **Provider-aware models.** Automatic Google/OpenRouter detection, live model
  discovery with provider metadata, thinking levels, retries, and usage
  accounting.
- **Safe, extensible tools.** Validated filesystem, shell, web, and code-search
  tools with fail-closed approvals and a subprocess or Docker sandbox.
- **MCP interoperability.** Tools from configured stdio, SSE, and Streamable
  HTTP servers join the same registry, validation, approval, timeout, and result
  pipeline.
- **Project-aware.** Typed settings, `GEMINI.md`/`AGENTS.md` context, assistant
  roles, slash commands, and persisted model/theme choices.

## Demo

The following early interface mockups illustrate the intended terminal
experience. Visuals and commands may change as implementation progresses.

<img src="./documentation/ui/model/Terminal-1.png" alt="Gemini CLI interactive workspace">

<img src="./documentation/ui/model/Terminal-2.png" alt="Gemini CLI command completion">

<table>
  <tr>
    <td width="50%" align="center">
      <strong>Context overview</strong>
    </td>
    <td width="50%" align="center">
      <strong>Model selection</strong>
    </td>
  </tr>
  <tr>
    <td>
      <img src="./documentation/ui/model/Terminal-3.png" alt="Gemini CLI context overview">
    </td>
    <td>
      <img src="./documentation/ui/model/Terminal-4.png" alt="Gemini CLI model selection">
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <strong>Authentication options</strong>
    </td>
    <td width="50%" align="center">
      <strong>Assistant roles</strong>
    </td>
  </tr>
  <tr>
    <td>
      <img src="./documentation/ui/model/Terminal-5.png" alt="Gemini CLI authentication options">
    </td>
    <td>
      <img src="./documentation/ui/model/Terminal-6.png" alt="Gemini CLI assistant roles">
    </td>
  </tr>
</table>

## Stack

| Area                    | Technology                              |
| ----------------------- | --------------------------------------- |
| Runtime                 | Python 3.11+                            |
| Model API               | Gemini through `google-genai`           |
| CLI                     | Typer                                   |
| Terminal UI             | Textual                                 |
| Validation and settings | Pydantic and Pydantic Settings          |
| Prompt templates        | Jinja                                   |
| Tool interoperability   | MCP over stdio, SSE, and Streamable HTTP |
| Isolation               | Docker or a resource-limited subprocess |
| Credential storage      | Operating system keyring                |
| Packaging               | `pyproject.toml` and `uv`               |
| Testing and quality     | pytest, Ruff, and mypy                  |

## Documentation

- [Architecture](./documentation/architecture.md) — package layout, runtime
  flows, and design decisions.
- [Development](./documentation/development.md) — setup, quality gates, and CI.
- [Tools and sandbox](./documentation/tools.md) — tool contract and built-in
  tool behavior.
- [MCP](./documentation/mcp.md) — server configuration, transports, commands,
  approval, and security.
- [Implementation plan](./documentation/plan.md) — historical phase plan.

## License

This project is licensed under the [Apache License 2.0](./LICENSE).
