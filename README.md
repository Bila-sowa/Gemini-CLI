<div align="center">
  <img src="https://raw.githubusercontent.com/Bila-sowa/Gemini-CLI/main/public/Banner.png" alt="Gemini CLI" width="1000">

  <h1>Gemini CLI</h1>

  <p><strong>A Gemini-first command-line agent for everyday work.</strong></p>

  <p>
    <a href="#about">About</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#highlights">Highlights</a> ·
    <a href="#demo">Demo</a> ·
    <a href="https://github.com/Bila-sowa/Gemini-CLI/blob/main/documentation/architecture.md">Architecture</a> ·
    <a href="#license">License</a>
  </p>
</div>

> [!NOTE]
> **Project status:** Alpha. The core agent runtime, terminal UI, and MCP
> integration are implemented (phases 0–9), and the package is available on
> [PyPI](https://pypi.org/project/gemini-cli-py/). RAG remains planned. The
> screenshots below are interface mockups rather than captures of the current
> UI.

## About

Gemini CLI is an early-stage, Gemini-powered command-line agent for coding,
research, writing, analysis, automation, and project work. It brings model
interaction, local tools, project context, and external integrations into one
focused terminal workflow.

Instead of acting only as a chat client, Gemini CLI runs an agent loop:
understand the task, choose an action, use an approved tool, observe the result,
and continue until the task is complete. The same core supports an interactive
terminal interface, a plain line interface, and script-friendly one-shot
commands.

The modular architecture is documented in
[Gemini Agent Architecture](https://github.com/Bila-sowa/Gemini-CLI/blob/main/documentation/architecture.md).

### Why it was created

Gemini CLI was started for two reasons:

1. **To complement existing tools.** Coding-focused assistants such as Claude
   Code are excellent at software workflows. This project explores a broader
   daily assistant that can also support research, writing, project knowledge,
   web tasks, and custom integrations without leaving the terminal.
2. **To learn by building.** The project is a practical environment for
   studying LLM agents, tool calling, streaming, context management, MCP,
   authentication, sandboxing, and production-oriented Python architecture.

It is not intended to replace every specialized tool. The aim is to provide a
single, extensible workspace that connects them when a task benefits from an
AI agent.

### What makes it different

The distinction is the combination of product focus and architecture:

- **Built for daily work, not one narrow workflow.** Coding, research,
  analysis, creative work, and automation share the same interface.
- **Gemini-first model experience.** Model selection, provider discovery,
  thinking controls, and usage information are treated as first-class concerns.
- **Automatic provider detection.** `login` identifies the provider from the
  key (Google for `AIza…`, OpenRouter for `sk-or-…`) and probes the registered
  endpoints when the prefix is unfamiliar, so `GEMINI_BASE_URL` is optional.
  Google uses the Gemini API through `google-genai`; OpenRouter uses its
  OpenAI-compatible Chat Completions API through `openai`. `--provider`
  overrides detection, and `GEMINI_BASE_URL` remains available for custom
  Gemini-native gateways. Opening `/model` discovers Gemini/Gemma tool-capable
  text models from the active endpoint and enriches their metadata with what
  the provider reports. `providers list` and `providers detect` expose provider
  information from the command line; `providers detect --verify` also probes
  the endpoints. OpenRouter reasoning is streamed into the UI as thoughts.
- **Interactive and scriptable.** A rich terminal conversation and a
  non-interactive command use the same agent runtime.
- **Role-based assistance.** Users can switch between versioned, prompt-only
  profiles such as Basic, Code, Creator, Analyser, and Poet. Roles define
  working priorities without changing sampling parameters; reasoning depth is
  controlled separately by thinking levels.
- **Explicit thinking control.** `/thinking`, `--thinking`, and
  `GEMINI_THINKING_LEVEL` select auto, minimal, low, medium, or high reasoning
  depth for models that support it. Gemini-native providers use
  `ThinkingConfig`; OpenAI-compatible providers send `reasoning_effort`.
- **One tool system.** Built-in capabilities and tools discovered through MCP
  are exposed through a common validated registry.
- **Safety at the execution boundary.** Sensitive actions use explicit
  approval, restricted paths, timeouts, and bounded output. Shell commands
  currently use a resource-limited subprocess backend; this is an execution
  boundary, not a kernel sandbox. A Docker backend exists at the library level
  but is not yet selectable through the CLI.
- **Project-aware behavior.** Repository instructions such as `GEMINI.md`,
  `AGENTS.md`, and `AGENT.md` can guide the agent without overriding security
  controls.
- **Transparent, learning-friendly design.** Components are separated so the
  agent loop, model adapter, tools, security layer, and UI can be understood
  and tested independently.

## Quick Start

Requires Python 3.11–3.13 and a Google Gemini or OpenRouter API key.

### Install from PyPI

With `uv`:

```bash
uv tool install --python 3.12 gemini-cli-py
```

Or with `pipx`:

```bash
pipx install gemini-cli-py
```

Authenticate and start a conversation:

```bash
gemini-cli-py login
gemini-cli-py chat
```

`login` verifies the key and stores it with its provider in the operating
system keyring. Use `--no-verify` to skip verification or `--provider` to
override detection. You can also provide `GEMINI_API_KEY` through the
environment instead of storing the key. Authentication is currently
API-key-only; Google OAuth is not implemented.

### Run from a local checkout

```bash
git clone https://github.com/Bila-sowa/Gemini-CLI.git
cd Gemini-CLI
uv sync --all-extras
uv run gemini-cli-py login
uv run gemini-cli-py chat
```

For local configuration, copy `.env.example` to `.env`. To add repository
instructions, copy `GEMINI.md.example` to `GEMINI.md`. A standard virtual
environment with `pip install .` also works, and `python -m gemini_cli` is
equivalent to the `gemini-cli-py` entry point after installation.

### Everyday commands

Run a single non-interactive request or choose the plain line interface:

```bash
gemini-cli-py run "Summarize this repository"
gemini-cli-py run "Design the migration plan" --thinking high
gemini-cli-py chat --no-tui
```

Both `chat` and `run` accept `--model`, `--role`, and `--thinking` overrides.
Inside interactive chat, `/help` lists the available commands, including
`/model`, `/role`, `/thinking`, `/context`, `/stats`, `/theme`, `/clear`, and
`/exit`.

The full-screen TUI and `chat --no-tui` share the same session commands.
Without a TUI, `/model`, `/role`, and `/thinking` open numbered text choices on
an interactive terminal, and accept explicit arguments in every mode;
`/context` prints a plain-text snapshot and `/auth` lists the available
methods. `/stats` toggles the statistics bar in the full-screen TUI and stores
that preference as `GEMINI_STATS_ENABLED`; `F2` toggles the same bar, so it can
re-enable a bar disabled by `/stats`. In line mode `/stats` is read-only: it
prints the startup statistics line again with current model, role, thinking
level, context usage, session token totals, and message count, without
changing the stored preference or `.env`. When statistics are disabled, future
TUI sessions start without the bar and line sessions omit the startup
statistics line, while line `/stats` still reprints the current statistics on
demand. In the full-screen TUI, `F1` opens the command and shortcut help and
`F3` or `/context` opens the workspace overlay with context usage, role, model,
theme, and shortcuts. Tool activity uses tighter vertical spacing, and speaker
prefixes add no extra horizontal padding before message text. Long sessions
keep only recent messages mounted and restore older batches when you scroll to
the top, re-trimming them when you return to the latest messages while keeping
the full transcript and input responsive. Routine
setting changes update the status bar or workspace without adding success
notices to the transcript; errors and actionable warnings remain visible.
Scrollbars are hidden on both axes without disabling mouse, keyboard, trackpad,
or programmatic scrolling, including horizontal scrolling in code blocks.
The prompt grows from one to several lines as needed; `Enter` sends the
message and `Ctrl+J` inserts a newline (as does `Shift+Enter` on terminals
that report it separately). Typing `/` opens command suggestions above the
prompt: `Up`/`Down` selects, `Tab` completes the highlighted command or static
argument choice, and `Esc` dismisses the popup without clearing the input.
`Enter` still sends the typed text instead of executing a highlighted
suggestion. `Ctrl+P` opens a searchable command palette at the same responsive
width as the selection menus; it provides the statistics bar toggle, workspace
details, command help, and safe session commands such as `/model`,
`/role`, and `/thinking`; during an active turn it only offers the non-mutating
UI actions. Line mode streams only the assistant's answer text; thinking and
tool-call activity are rendered only in the full-screen TUI. `Ctrl+C` stops the
current turn without ending the session. `/theme` is available only in the
full-screen UI. Non-interactive input never waits for a menu or approval
prompt: sensitive tools fail closed, while errors and diagnostics go to
`stderr` instead of contaminating the assistant's `stdout`.

Inspect configuration and providers:

```bash
gemini-cli-py config show
gemini-cli-py providers list
gemini-cli-py providers detect --verify
```

Shell commands have a 300-second default timeout for coding and test workloads.
Set `GEMINI_SHELL_TIMEOUT_SECONDS` to override it.

Configure and probe an MCP server:

```bash
gemini-cli-py mcp add filesystem --command npx \
  --arg -y --arg @modelcontextprotocol/server-filesystem \
  --arg /absolute/project
gemini-cli-py mcp list --probe
gemini-cli-py mcp test filesystem
```

Other available commands are `logout`, `auth status`,
`config set <key> <value> [--global]`, and `mcp remove <name>`. Prefix commands
with `uv run` when using the local checkout.

## Highlights

- **One agent, multiple interfaces.** A full-screen Textual TUI, a plain line
  REPL, and one-shot `run` share the same agent runtime. The TUI and line REPL
  also share session commands, runtime rebuilding, context reporting, and turn
  cancellation; only the presentation differs.
  Non-interactive runs fail closed when a tool needs approval.
- **Rich terminal workflow.** A conversation-first layout, on-demand overlay
  panels, a toggleable `/stats` statistics bar (also `F2`), slash-command
  autocomplete with argument suggestions, a curated `Ctrl+P` command palette,
  streaming GitHub-flavored Markdown,
  collapsible thought and tool activity,
  estimated context-window usage, dark/light themes, code copying, and Escape
  cancellation are built into the TUI. The `GEMINI CLI` wordmark is the first
  item of the scrollable transcript and scrolls away with history (and returns
  after `/clear`). The single-line status bar starts below the wordmark with
  its rounded frame and padded spacing, then sticks to the top of the
  transcript while scrolling; it shrinks to model, thinking level, and context
  percentage on narrow or short terminals, and menus, dialogs, and overlays
  are bounded to the viewport.
- **Provider-aware models.** Automatic Google/OpenRouter detection, live model
  discovery with provider metadata, thinking levels, and session token
  accounting.
- **Safe, extensible tools.** Eight built-in filesystem, shell, web, and
  code-search tools with schema validation, fail-closed approvals, and
  resource-limited subprocess execution.
- **MCP interoperability.** Tools from configured stdio, SSE, and Streamable
  HTTP servers join the same registry, validation, approval, timeout, and result
  pipeline.
- **Project-aware.** Typed layered settings, `GEMINI.md`/`AGENTS.md`/`AGENT.md`
  context, assistant roles, and slash commands. Interactive model, role,
  thinking, theme, and `/stats` changes are persisted in the project `.env`
  file; command-line overrides are not persisted.
- **Observable without exposing prompts.** JSONL application logs, optional
  telemetry, secret redaction, and no prompt content or raw tool arguments in
  telemetry events.

## Demo

The following early interface mockups illustrate the intended terminal
experience. Visuals and commands may change as implementation progresses.

<img src="https://raw.githubusercontent.com/Bila-sowa/Gemini-CLI/main/documentation/ui/model/Terminal-1.png" alt="Gemini CLI interactive workspace">

<img src="https://raw.githubusercontent.com/Bila-sowa/Gemini-CLI/main/documentation/ui/model/Terminal-2.png" alt="Gemini CLI command completion">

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
      <img src="https://raw.githubusercontent.com/Bila-sowa/Gemini-CLI/main/documentation/ui/model/Terminal-3.png" alt="Gemini CLI context overview">
    </td>
    <td>
      <img src="https://raw.githubusercontent.com/Bila-sowa/Gemini-CLI/main/documentation/ui/model/Terminal-4.png" alt="Gemini CLI model selection">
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
      <img src="https://raw.githubusercontent.com/Bila-sowa/Gemini-CLI/main/documentation/ui/model/Terminal-5.png" alt="Gemini CLI authentication options">
    </td>
    <td>
      <img src="https://raw.githubusercontent.com/Bila-sowa/Gemini-CLI/main/documentation/ui/model/Terminal-6.png" alt="Gemini CLI assistant roles">
    </td>
  </tr>
</table>

## Stack

| Area                    | Technology                              |
| ----------------------- | --------------------------------------- |
| Runtime                 | Python 3.11–3.13                        |
| Model APIs              | `google-genai` and OpenAI-compatible `openai` |
| CLI                     | Typer and Rich                          |
| Terminal UI             | Textual                                 |
| Validation and settings | Pydantic and Pydantic Settings          |
| Prompt templates        | Jinja                                   |
| Tool interoperability   | MCP over stdio, SSE, and Streamable HTTP |
| Shell execution         | Resource-limited subprocess             |
| Credential storage      | Operating system keyring                |
| Packaging               | `pyproject.toml` and `uv`               |
| Testing and quality     | pytest, Ruff, and mypy                  |

## Documentation

- [Architecture](https://github.com/Bila-sowa/Gemini-CLI/blob/main/documentation/architecture.md) — package layout, runtime flows, and design decisions.
- [Development](https://github.com/Bila-sowa/Gemini-CLI/blob/main/documentation/development.md) — setup, quality gates, and CI.
- [Tools and sandbox](https://github.com/Bila-sowa/Gemini-CLI/blob/main/documentation/tools.md) — tool contract and built-in tool behavior.
- [MCP](https://github.com/Bila-sowa/Gemini-CLI/blob/main/documentation/mcp.md) — server configuration, transports, commands, approval, and security.
- [Implementation plan](https://github.com/Bila-sowa/Gemini-CLI/blob/main/documentation/plan.md) — historical phase plan.

## License

This project is licensed under the
[Apache License 2.0](https://github.com/Bila-sowa/Gemini-CLI/blob/main/LICENSE).
