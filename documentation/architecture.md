# Gemini Agent Architecture

## Overview

`gemini_cli` is a command-line AI agent built around the Gemini API. The
project is organized as a layered Python package so that the user interface,
agent orchestration, model integration, tools, security boundaries, and
configuration can evolve independently.

The architecture has the following goals:

- provide both interactive and one-shot command-line workflows;
- keep the agent loop independent from a specific user interface;
- isolate provider SDK details behind dedicated LLM clients;
- expose built-in and MCP-provided capabilities through one tool abstraction;
- require explicit approval for potentially dangerous operations;
- support project-specific instructions and predictable configuration
  precedence;
- make core behavior testable without network access or real credentials.

This document describes the intended architecture represented by the proposed
project structure. It is a design target rather than a statement that every
module has already been implemented.

## High-Level Design

```text
User
  |
  v
CLI commands / interactive TUI
  |
  v
Agent loop <----> Session and context manager
  |
  +-----------> Gemini LLM client
  |
  +-----------> Tool registry
                   |
                   +-- Built-in tools
                   +-- MCP tools
                   +-- Sandbox and approval layer

Cross-cutting services: configuration, authentication, logging, and telemetry
```

The CLI accepts user input and delegates execution to the core agent. The
agent maintains conversation state, sends model requests, interprets tool
calls, executes approved tools, records observations, and repeats until it can
return a final response. The LLM and tool layers are accessed through narrow
interfaces so that they can be replaced with test doubles.

## Package Layout

```text
gemini_cli/
├── src/
│   └── gemini_cli/
│       ├── __init__.py
│       ├── __main__.py
│       ├── py.typed
│       ├── cli/
│       │   ├── __init__.py
│       │   ├── app.py
│       │   ├── command_arguments.py
│       │   ├── notices.py
│       │   ├── session_controller.py
│       │   ├── session_options.py
│       │   ├── slash_commands.py
│       │   ├── turn.py
│       │   ├── commands/
│       │   │   ├── chat.py
│       │   │   ├── run.py
│       │   │   ├── auth.py
│       │   │   ├── mcp.py
│       │   │   └── config.py
│       │   └── tui/
│       │       ├── __init__.py
│       │       ├── activity.py
│       │       ├── app.py
│       │       ├── clipboard.py
│       │       ├── markdown.py
│       │       ├── repl.py
│       │       ├── themes.py
│       │       └── widgets.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── agent.py
│       │   ├── session.py
│       │   ├── streaming.py
│       │   └── context_manager.py
│       ├── evals/
│       │   ├── __init__.py
│       │   └── roles.py
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── catalog.py
│       │   ├── client.py
│       │   ├── models.py
│       │   ├── openai_client.py
│       │   ├── providers.py
│       │   ├── retry.py
│       │   ├── types.py
│       │   └── prompts/
│       │       ├── system.py
│       │       └── templates/
│       │           └── *.jinja2
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── registry.py
│       │   ├── filesystem/
│       │   ├── shell/
│       │   ├── web/
│       │   └── code/
│       ├── mcp/
│       │   ├── __init__.py
│       │   ├── adapter.py
│       │   ├── client.py
│       │   ├── discovery.py
│       │   ├── schema.py
│       │   └── server_config.py
│       ├── sandbox/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── docker_backend.py
│       │   ├── subprocess_backend.py
│       │   └── approval.py
│       ├── auth/
│       │   ├── __init__.py
│       │   ├── oauth.py
│       │   ├── api_key.py
│       │   ├── providers.py
│       │   └── credentials_store.py
│       ├── config/
│       │   ├── __init__.py
│       │   ├── settings.py
│       │   ├── env_file.py
│       │   ├── project_context.py
│       │   ├── roles.py
│       │   └── defaults.py
│       └── telemetry/
│           ├── __init__.py
│           └── logger.py
├── tests/
│   ├── conftest.py
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── documentation/
│   ├── architecture.md
│   └── tools.md
├── .env.example
├── .github/workflows/ci.yml
├── .python-version
├── pyproject.toml
├── README.md
├── GEMINI.md.example
└── uv.lock
```

The `src` layout prevents accidental imports from the repository root and
ensures that local development exercises the installed package in the same way
as production usage.

## Component Responsibilities

### Application entry points and CLI

`gemini_cli.__main__` is the module entry point for `python -m
gemini_cli`. It contains minimal bootstrapping and delegates command
registration and argument parsing to `cli/app.py`.

The `cli` package is an adapter between users and the application core:

- `app.py` registers commands and turns expected failures into exit codes;
- `runtime.py` builds the agent runtime lazily — it resolves the API key,
  loads project context, registers the built-in tools, selects the sandbox
  backend, and assembles the agent;
- `waiting.py` provides the model-wait tracker and the Rich spinner used by
  `run` and the line fallback;
- `turn.py` owns the shared lifecycle of one agent turn: it consumes agent
  events, tracks the model-wait state, and decides when a stop request cancels
  an active model stream or waits for the current tool batch;
- `slash_commands.py` is the single registry for interactive slash commands:
  it declares canonical names, aliases, descriptions, argument metadata, and
  interface availability (only `/theme` requires the full-screen UI; `/stats`
  is available in both), then
  parses case-insensitive input and resolves exact names, aliases, or unique
  prefixes. Resolution and help are filtered by interface capability, so
  commands unavailable in the line interface are not advertised or suggested.
  Ambiguous prefixes and misspellings produce a safe suggestion instead of
  executing a command;
- `command_arguments.py` validates `/model`, `/role`, `/thinking`, and
  `/theme` arguments. Models must be registered; roles, thinking levels, and
  themes must match the configured choices, and close misspellings receive a
  `Did you mean ...?` suggestion;
- `notices.py` centralizes the role-weight and thinking-level explanations
  shared by interactive and one-shot output;
- `session_controller.py` executes the meaningful session commands once for
  both interfaces: it owns the active runtime and session, rebuilds runtimes,
  updates session fields, persists model/role/thinking/statistics-display
  changes in `.env`, reports notices, and requests a selection through an
  injected chooser when a command has no argument. It performs no terminal I/O
  and never imports Textual;
- `session_options.py` holds the menu entries, descriptions, provider labels,
  discovery summaries, authentication descriptions, plain-text context
  formatting, and the updated statistics line shared by both interfaces;
- `commands/chat.py` starts an interactive conversation with optional
  `--model`, `--role`, and `--thinking` overrides;
- `commands/run.py` performs a single non-interactive request with the same
  overrides and is suitable for scripts and CI jobs;
- `commands/auth.py` manages login, logout, and status;
- `commands/config.py` reads and updates user-facing configuration;
- `commands/mcp.py` lists, adds, removes, and probes configured MCP servers;
  MCP configuration is user-owned data and does not require API credentials;
- `tui/app.py` is the full-screen Textual application: a conversation-first
  layout with a padded rounded status bar (version, model, thinking level,
  and context usage), a scrollable conversation whose first item is the
  `GEMINI CLI` wordmark, and a prompt. The wordmark scrolls with the
  transcript and is restored after `/clear`; the status bar starts beneath it
  and sticks to the top of the conversation while scrolling. `/stats` and
  `F2` toggle this statistics bar and persist the choice as
  `GEMINI_STATS_ENABLED`, so a disabled bar stays hidden on later launches
  and either control can re-enable it. `F1` opens command and shortcut help,
  `F3` or `/context` opens the workspace overlay, and `Esc` stops the active
  turn outside modals. The DOM retains the latest 40 messages; scrolling to
  the top restores batches of 10 immediately preceding messages with the same
  views, themes, Markdown, activity details, and copy controls while preserving
  the scroll anchor. Returning to the tail or appending new messages re-trims
  mounted views back to the limit. Tail scrolling is coalesced per refresh and
  disabled while the user reads older history; `/clear` drops both mounted and
  detached views.
  All TUI scrollbars use hidden visibility and zero-width/height gutters on
  both axes, while overflow containers retain mouse, keyboard, trackpad, and
  programmatic scrolling, including horizontal code-block scrolling;
- `tui/activity.py` renders inline collapsible activity lines with thoughts,
  tool calls, web fetches, statuses, and bounded output previews. File writes
  start with a neutral `write` summary and switch to `create` or `overwrite`
  from the result metadata, so an existing-file replacement is never presented
  as file creation. Thought details grow to their content height and use the
  conversation's outer scroll instead of a clipped inner viewport. Activity
  lines have no extra bottom margin, and both speaker prefixes rely on their
  built-in trailing space without additional horizontal padding;
- `tui/markdown.py` renders user and assistant messages with the Textual GFM
  parser, sanitizes control sequences, adds inline `<u>`, and keeps links
  non-clickable;
- `tui/clipboard.py` copies code blocks and finished mouse selections through
  native desktop helpers and saves a private fallback file when neither a
  helper nor OSC 52 is available;
- `tui/composer.py` provides the auto-growing multiline prompt on top of
  Textual's `TextArea`. `Enter` submits, `Ctrl+J` inserts a newline (and
  `Shift+Enter` where the terminal reports it), and CSS bounds the composer
  height on roomy and compact viewports;
- `tui/completion.py` renders the non-focusable slash-command suggestion
  popup above the composer. Suggestions come from `complete_slash()` in
  `slash_commands.py`, which uses the shared command registry for canonical
  names, aliases, descriptions, fullscreen availability, and static argument
  choices; the popup overlays the conversation without changing its height;
- `tui/palette.py` defines the curated actions exposed through Textual's
  built-in `Ctrl+P` command palette. The app supplies them via
  `get_system_commands()`, replacing Textual's default system commands
  (screenshot, maximize, keys, quit) with UI actions and adapters over the
  existing slash-command handlers. The palette container uses the same
  responsive width as modal menus (`90%`, capped at 84 columns) so it stays
  clear of the screen edges;
- `tui/layout.py` derives compact-mode breakpoints and wordmark visibility
  from the terminal size; narrow or short viewports shorten the status line,
  bound overlay content, and keep modal widths and heights relative to the
  screen, while the wordmark is hidden only below the width needed for its
  artwork;
- `tui/widgets.py` contains the logo, status bar, scroll-aware
  `ConversationView`, message view, help/workspace `PanelScreen`, approval
  modal, selection menu, and legacy role bar/context widgets kept for
  compatibility;
- `tui/repl.py` is the plain line interface for `--no-tui`, pipes, and CI.
  It invokes the same session controller as the TUI, renders selections as
  numbered text prompts on an interactive terminal, requires explicit
  arguments when input is not interactive, prints the statistics line on
  startup when enabled, and repeats the updated statistics line whenever
  `/stats` is invoked without changing any setting;
- `tui/themes.py` keeps the dark and light palettes separate from behavior and
  derives the Textual themes used by Markdown blocks. The app CSS uses Textual
  theme variables (`$background`, `$surface`, `$primary`, `$text`) so modal
  screens follow the active palette; message widgets expose `apply_theme()` to
  refresh speaker prefixes, hints, and errors after a theme change.

The TUI streams agent events into the conversation, opens a modal confirmation
for sensitive tool calls, and uses modal menus for role, model, thinking level,
and authentication selection. The wordmark lives inside the scrolling
transcript rather than staying pinned to the screen. The status bar is an
overlay that follows its flow spacer below the wordmark and clamps to the top
of the conversation once that spacer scrolls past the viewport, giving a
sticky header with a rounded frame and padded spacing. `/stats` and `F2`
toggle the statistics bar and persist `GEMINI_STATS_ENABLED`. The line
interface reads that shared preference for its startup statistics line, but
its own `/stats` command is read-only: it reprints the startup statistics line
with the latest session totals and never changes the preference or `.env`.
Context usage, active role, thinking level, and theme are shown on demand in
the workspace overlay, and modal overlays inherit the active compact layout and
return focus to the prompt when closed. The line interface uses the same
controller and operation set: on an interactive terminal the same commands
open numbered text choices, `/context` prints a plain-text snapshot, and
`/auth` describes the available methods. Line mode
streams only the assistant's answer text;
thinking and tool-call activity remain TUI-only presentation. In a non-TTY pipe
or CI run it never prompts for a missing argument, requires no interactive
approval callback (sensitive tools fail closed), and keeps errors and
diagnostics off `stdout`, so the assistant response stays script-friendly.
`/theme` is the only command that requires the full-screen UI and is not part
of the line interface. The TUI suppresses routine success notices for settings,
statistics, model discovery, and `/clear`; visible state remains available in
the status bar and workspace. Errors, compatibility warnings, persistence
failures, authentication instructions, and explicitly requested help remain in
the transcript, while line-mode command output is unchanged.

Model, role, and thinking changes rebuild the runtime and are written
atomically to the project `.env` file, so the next session starts with the same
choices. `/thinking` selects `auto`, `minimal`, `low`, `medium`, or `high`; the
status bar shows the active level as `• high` between the model and context
fields, and shows `n/a` when the current model does not support the selection.
Changing the model also explains when the selected thinking level has no effect
on it. The TUI treats only slash-prefixed input as a command; other text is sent
to the agent. A non-TTY environment falls back to line mode.

In the full-screen TUI, single-line input starting with `/` opens autocomplete
suggestions from the command registry. `Up` and `Down` move the highlight,
`Tab` accepts the highlighted completion, and `Esc` dismisses the popup before
any turn-stop handling. `Enter` continues to submit exactly what was typed so
a suggestion is never executed accidentally. Suggestions are hidden for
multi-line text, non-command input, while the caret is not at the end, and
while a turn is active; compact viewports show fewer rows.

The `Ctrl+P` command palette is available from the main workspace and is
blocked while another modal is open. It reuses the existing slash-command
handlers for model, role, thinking level, theme, and authentication, and adds
the statistics-bar toggle, workspace details, and command help. Destructive operations
(`/clear`, `/reset`) are intentionally not exposed. During an active turn only
the non-mutating UI actions remain in the palette.

User and assistant messages are parsed as Markdown after the speaker prefix,
which stays separate so a user turn is not bold as a whole. Streaming reuses
`Markdown.get_stream()` and a final `update()` ensures a partially received
fence or emphasis run is rendered correctly. Inline `<u>` is supported through
a small block mixin on top of the upstream GFM parser; raw HTML is not
executed, and links are styled but never opened automatically. Fenced code
blocks carry a `copy` button in their toolbar that copies the block contents
to the terminal clipboard. Releasing a mouse selection anywhere in the TUI
also copies the selected text automatically and confirms it with a short
notification, using the same helper-first clipboard chain.

In the TUI, thoughts and tool calls are rendered as inline collapsible lines
inside the assistant message, between the text segments the model streams.
Line mode intentionally omits this activity so its output stays focused on the
answer. Activity text
is muted so it stays secondary to the answer, with a leading type emoji and a
status emoji (`⏳`, `✅`, `❌`, `🚫`, `⏹️`). A thought line shows its duration
(`🧠 thought • 11.3s ✅`); a tool line summarizes the action
(`🌐 search: https://…`, `📝 create notes.md`, `💻 run: ls -la`). Expanding a
line shows the thought text, tool arguments, status, duration, and a bounded
preview of command output. Errors and denied actions use the theme error color
and a bold title; stopped activity stays muted. Activity is presentation-only:
it is not added to the session history or sent back to the model. Long output
is sanitized and truncated, with the number of hidden lines shown.

`run`, the line fallback, and the TUI all show an animated waiting indicator
while the agent is awaiting a model response. One-shot `run` drives its Rich
indicator directly with `ModelWaitTracker`; the interactive interfaces share
`TurnRunner`. In every case the indicator disappears as soon as a response
chunk arrives, and it is suppressed while a tool call is in flight, so it never
overlaps streamed text or tool execution. The CLI variants write to `stderr`
and stay disabled when that stream is not a terminal.

While a turn is active, the TUI prompt placeholder explains how to stop, for
example `Gemini is responding — press Esc to stop`; during tool execution it
changes to a message about stopping after the running tools finish. Escape and
`Ctrl+C` cancel the current model stream immediately. During tool execution
both record the request and stop after the current tool batch, before the next
model request. The runner checks the agent's actual tool-execution state, so a
tool-call delta still arriving inside the model stream does not postpone an
immediate stop. Escape or `Ctrl+C` on an approval prompt denies that call and
also stops the turn after the resulting observation. The partial assistant
text is kept in the session, the input is re-enabled, and the context status is
refreshed. Cancelled streams are reported to telemetry with the `cancelled`
status.

Commands that do not need the agent — help, version, auth, and config — never
resolve credentials. The one-shot `run` command uses no approval callback, so
destructive tools stay denied outside the interactive UI.

CLI modules should validate and normalize input, call application services,
and format output. They should not implement agent reasoning, credential
storage, or tool execution directly.

### Core agent runtime

The `core` package owns model-independent orchestration and never imports the
`cli` or `tui` packages.

`core/agent.py` implements the think-act-observe loop:

1. Validate the user message against `Settings.max_input_chars` and append it
   to the session.
2. Fit the history to the model window, export tool declarations, and stream a
   response.
3. Emit text and thinking events as they arrive and buffer complete tool calls.
4. Record usage, retry an empty response, or continue a response truncated by
   the output-token limit; recovery is bounded per user turn.
5. Record the completed assistant turn, refresh the context-window status,
   then check the iteration limit for the current user turn.
6. For each tool call, check approval, dispatch through the registry, and add
   exactly one observation — including denied, unknown, and failed calls.
7. Repeat until the model answers without tool calls or the turn's limit is
   reached.

The iteration limit applies to one user turn; starting a new message in the
same session does not inherit stale loop usage, while history and token
totals remain intact. The agent separately exposes whether a tool is actually
executing; a streamed tool-call request alone is still part of the model phase
for cancellation purposes. The agent depends on a small `ChatClient` protocol
rather than the concrete Gemini client, so the loop can be tested with
scripted fakes.

`core/session.py` keeps the ordered history, tool calls, observations, token
totals, and cumulative think-act-observe count. Observations are keyed by call
id so the tool name is available when Gemini needs it.

`core/context_manager.py` estimates tokens locally and trims the oldest
indivisible groups first. It never separates an assistant tool call from its
observations, never removes the most recent messages, and keeps the history
starting with a user turn.

`core/context_tracker.py` derives how much of the active model's context
window a conversation occupies. The estimate reuses the same token heuristic
as `ContextManager` (system prompt, tool declarations, and the fitted
history), and the percentage is measured against the input budget
`context_window - max_output_tokens`. The status is a view of one session, not
persisted state: `/clear`, a model change, or a future restored session
recomputes it from the conversation history. No quota file is written, and the
provider is not assumed to expose a remaining-token endpoint.

`core/streaming.py` defines the stable `AgentEvent` contract. Both the
interactive TUI and non-interactive command can consume these events without
importing a provider SDK.

### LLM integration

The `llm` package isolates all provider-specific behavior:

- `types.py` holds the provider-neutral message, tool-call, usage, stream, and
  error types that every client shares, so higher layers never import a
  provider SDK;
- `client.py` wraps the `google-genai` SDK and maps SDK request and response
  types to the internal models;
- `openai_client.py` wraps the official `openai` SDK for OpenAI-compatible
  providers such as OpenRouter. It maps Chat Completions messages, function
  tools, streamed deltas, reasoning text, and usage onto the same domain types,
  so the agent loop, session, and UI are unaware of the wire protocol. Both raw
  `reasoning`/`reasoning_content` strings and structured OpenRouter
  `reasoning_details` are accepted; encrypted reasoning is never displayed;
- `models.py` defines supported Gemini and Gemma models and controlled fallback
  behavior, such as switching from a Pro model to Flash when policy allows it.
  Each entry declares the thinking levels it supports; Gemini 3/4 families
  support `minimal`/`low`/`medium`/`high`, Gemini 3.1 Pro omits `minimal`, and
  Gemini 2.5, Gemma, and custom models expose no thinking controls. Entries also
  record provider sampling-capability metadata; roles themselves are
  prompt-only and never send sampling overrides.
  `resolve_model()` accepts a well-formed but unregistered name as a custom
  model with generic metadata and no fallback, while `get_model()` remains
  strict for internal registry lookups. The built-in registry supplies
  published metadata; discovery can enrich those entries and register
  additional Gemini/Gemma tool-capable models with provider metadata or
  conservative defaults. Non-Gemini entries are ignored;
- `retry.py` applies bounded exponential backoff to transient failures and
  rate limits;
- `prompts/system.py` composes trusted system instructions;
- `prompts/templates/` stores version-controlled Jinja templates for reusable
  prompts.

`llm/providers.py` is the registry of API providers. Each entry declares the
wire protocol it speaks (`api_style`): Google and custom gateways use the
Gemini-native API, while OpenRouter uses its OpenAI-compatible
`https://openrouter.ai/api/v1` endpoint. The CLI detects the provider from the
API key: an `AIza…` key selects Google, an `sk-or-…` key selects OpenRouter, and
an unrecognised prefix is probed against the registered endpoints during
`login` (Google first). Verification follows the provider's protocol: Gemini
lists models through the SDK, OpenAI-compatible providers list `/models` with a
Bearer token. The detected provider is stored next to the key in the keyring;
`login --provider` overrides the choice explicitly. `GEMINI_BASE_URL` is an
optional escape hatch for custom gateways and wins over detection; a custom URL
is always treated as Gemini-native. Settings accept an empty value
(auto-detect) and reject malformed, credential-bearing, or query-bearing
overrides before a request is made. The runtime selects the client from
`api_style`: Gemini-native providers use `GeminiClient`, OpenAI-compatible
providers use `OpenAIClient`, and both stream the same domain events. Discovery
is explicit — `/model` in the TUI and the line-mode `/model` command query the
endpoint — and a failed lookup is reported without breaking the session. Gemini
catalogues are read through the SDK; OpenAI-compatible catalogues are read from
`GET /models` with a Bearer token so provider metadata such as
`supported_parameters` is available. The catalogue is reduced to
Gemini/Gemma chat models that produce text and advertise function tools (image,
audio, live, embedding, decision, and non-Google entries are dropped). Built-in
models keep their published metadata and gain provider display names, context
windows, limits, and capability hints when the catalogue supplies them.
Additional Gemini/Gemma models are registered with provider metadata or
conservative defaults and no fallback. Models the provider does not offer are
hidden from the menu, while the currently configured model stays visible with a
warning. An empty or failed catalogue leaves every known model available so the
application keeps working offline. Provider ids that prefix names (for example
`google/gemini-3.8-flash`) map back to the canonical model; requests use the
provider id while the UI keeps the stable name. When discovery has not run, an
OpenAI-compatible provider's namespace is used to qualify a registered name.
Discovery also records a summary of how many entries were reported, how many
were usable, and how many provider-only models were registered; the `/model`
menu shows the provider name and the summary. `providers list` and
`providers detect` expose the same registry and key detection from the command
line.

Untrusted user or tool content must remain separate from system instructions.
Fallbacks and retries must be bounded, observable, and restricted to errors
that are safe to retry.

Streaming yields text deltas as they arrive, but tool calls are buffered until
their arguments are complete so partial JSON never reaches tool dispatch.
`generate()` retries transient failures and then tries the registry fallback
once; the clients never replay a failed stream, because that would duplicate
emitted text. Both streaming clients preserve the provider's `finish_reason` on
the terminal event. The agent makes at most two recovery requests for empty
responses and continues truncated text with an internal continuation message;
tool calls from a truncated response are never dispatched (announced calls are
closed with an error) and the response is continued or reported after the
retry bound. A normal text answer still ends the turn immediately, and
exhausted recovery produces an explicit error instead of a silent successful
completion.

`thinking_level` is a global setting, independent of the assistant role.
`auto` leaves the provider default untouched; an explicit level is sent as
`ThinkingConfig.thinking_level` for Gemini-native providers and as
`reasoning_effort` for OpenAI-compatible providers, and only when the resolved
model advertises the level. OpenRouter exposes reasoning text as streamed
deltas; the client marks those deltas as thoughts, so the TUI and line mode show
them as `THINKING` output. Fallback models receive a freshly built
configuration, so a level is dropped or added according to the fallback model's
capabilities. The setting is not a fine-tuning mechanism: provider weights never
change.

Role definitions live in `config/roles.py`. Each built-in role declares its
canonical name, display label, menu description, prompt template, and prompt
version; the role name list, prompt rendering, menu options, and argument
validation all read from that catalog. Roles are prompt-only: no temperature,
top-p, or top-k overrides are attached to a role, and model-side controls such
as `thinking_level` remain global. Immediately before delivering a role,
bump its `prompt_version` in the catalog.

Role templates follow a shared structured contract while extending
`base.jinja2`: a short mission, ordered priorities, output expectations, and
role-specific boundaries. The base template holds the trusted core rules and
states that role sections add priorities but never override them. Role
fragments stay concise, avoid duplicating base policy or prescribing
step-by-step reasoning, and remain separate from tool instructions and the
delimited untrusted project context. Role changes swap only the system prompt.

`evals/roles.py` provides an opt-in, versioned evaluation harness for role
prompts. It combines deterministic checks for format, required elements, and
refusal boundaries with optional rubric judging by a separate model. It runs
as a dry-run plan by default without resolving credentials; live provider calls
require an explicit `--live` flag, are never part of CI, and report pass/fail
results with token usage and latency.

Gemini 3 function-call parts can carry an opaque `thought_signature`.
`ToolCallRequest` stores it outside `repr` and `_contents_from()` puts it back
on the matching `Part` unchanged; signatures are never logged, and unsigned
parallel sibling calls remain unsigned. Adjacent same-role contents are merged,
so several parallel function responses travel as one `user` turn and the
provider's required user/model alternation is preserved.

### Tool system

The `tools` package provides a common interface for capabilities available to
the agent.

`tools/base.py` defines the `BaseTool` contract and Pydantic schemas for
validated parameters and structured results. `tools/registry.py` registers
tools, resolves unique names, exports model-facing schemas, and dispatches
validated calls.

Built-in tools are grouped by capability:

- `filesystem/` reads, writes, edits, and searches files. Tool declarations and
  the shared prompt direct models to `edit_file` for targeted changes and
  reserve `write_file` for new files or intentional full-file replacement;
- `shell/` executes commands through an approved sandbox backend;
- `web/` fetches resources and performs grounded Google Search;
- `code/` provides source-oriented search operations.

All tools should return structured errors rather than leaking backend-specific
exceptions into the agent loop. File paths, command arguments, URLs, and model
generated parameters must be validated before execution.

### Model Context Protocol integration

The `mcp` package extends the tool registry with tools exposed by external MCP
servers:

- `client.py` manages MCP sessions over stdio, SSE, and Streamable HTTP through
  the official MCP SDK. It owns startup, initialization, discovery, calls,
  timeouts, and cleanup;
- `server_config.py` validates server declarations and atomically stores them in
  the user-owned `~/.gemini-cli/mcp.toml`. Project configuration cannot add MCP
  servers because a stdio declaration is an arbitrary command;
- `schema.py` converts an MCP `inputSchema` into a Pydantic parameter model for
  common JSON Schema constructs and falls back to a permissive model for complex
  schemas;
- `adapter.py` exposes one MCP tool as a `BaseTool`, sanitizes names to the
  provider's tool-name rules, and maps annotations to approval risk;
- `discovery.py` connects each enabled server independently, registers its tools,
  resolves name conflicts by prefixing the server name, and returns the live
  clients for shutdown.

MCP tools follow the same validation, approval, timeout, and result-handling
rules as built-in tools. `readOnlyHint` maps to a read, `destructiveHint` maps to
a destructive action, and unannotated tools default to a write. A server-level
risk override wins. A failed server is logged and skipped; it does not prevent
the CLI from starting with built-in tools.

### Sandbox and approvals

The `sandbox` package is the security boundary for operations that affect the
host system.

`sandbox/base.py` defines the backend protocol and `ExecutionResult`.
`subprocess_backend.py` provides a local execution boundary constrained by
working-directory validation, a timeout, bounded output, and a minimal
environment. It is not a kernel sandbox: commands can still reach the host
network and files outside the allowed root. `docker_backend.py` provides
stronger isolation through an optional ephemeral container with no network by
default, dropped capabilities, resource limits, and a read-only project mount.
`approval.py` classifies sensitive actions and coordinates explicit user
confirmation before execution; the policy is fail-closed.

The agent must use the sandbox abstraction rather than invoking shell commands
directly. Denied, timed-out, or resource-limited operations should be reported
as normal tool results so the agent can recover safely.

### Authentication and credentials

The `auth` package supports Google OAuth and API-key authentication.
`api_key.py` resolves the key and decides the endpoint with the precedence
`GEMINI_BASE_URL` > stored provider > key prefix > Google. `commands/auth.py`
performs the login-time probe when the prefix is unknown, using the Gemini
`models.list` call or an OpenAI-compatible `GET /models` with Bearer auth
depending on the provider's `api_style`, then stores the resulting provider id. `credentials_store.py` is the only component responsible
for persistent secret storage and should use the operating system keyring where
available. It stores the key and the provider id in separate keyring slots;
neither tokens nor provider metadata are written to source-controlled
configuration. Tokens and API keys must never appear in prompts or telemetry.

The CLI initiates authentication, but the LLM client consumes credentials
through the authentication abstraction. This separation prevents UI concerns
from leaking into model requests.

### Configuration and project context

The `config` package owns typed configuration and instruction discovery:

- `defaults.py` contains safe built-in defaults, including thinking levels and
  terminal themes, and derives available role names from the built-in catalog
  in `roles.py`; that catalog owns each role's name, label, description,
  template, and prompt version;
- `settings.py` loads and validates settings with the precedence `environment
  variables > project configuration > global configuration > defaults`, and
  validates `role`, `thinking_level`, and `theme` against their registered
  choices; MCP startup/call timeouts, output limits, enablement, and an optional
  configuration path are part of the same settings object. `mcp_config_path` is
  blocked in project configuration because it selects a trust boundary;
- `env_file.py` updates one dotenv key atomically, preserving comments and
  unrelated entries; the TUI uses it for `GEMINI_MODEL`, `GEMINI_ROLE`,
  `GEMINI_THINKING_LEVEL`, `GEMINI_THEME`, and `GEMINI_STATS_ENABLED`;
- `project_context.py` discovers and reads project instructions such as
  `GEMINI.md` and `AGENTS.md`.

Configuration loading should produce one validated settings object during
startup. Lower layers receive explicit settings or focused configuration
objects instead of reading environment variables independently.

Project context is untrusted input. It can guide agent behavior, but it cannot
override security controls, credential handling, or approval requirements.

### Telemetry and logging

`telemetry/logger.py` configures structured application logging and optional
telemetry. Telemetry is disabled when the user opts out and must exclude prompt
content, secrets, personal data, and raw tool output by default. Useful events
include model selection, latency, token usage, retries, tool duration, and
sanitized error categories.

## Runtime Flows

### Interactive chat

1. `python -m gemini_cli chat` enters through `__main__.py` and `cli/app.py`.
2. Configuration, project context, credentials, and tool definitions are
   loaded.
3. The TUI creates a session and forwards user messages to the agent.
4. The agent streams model events through `core/streaming.py`.
5. Tool calls are validated, approved when required, and executed through the
   registry.
6. Observations are appended to the session and the loop continues.
7. The final response is rendered by the TUI and the session remains available
   for the next message.

### One-shot execution

The `run` command uses the same configuration, session, agent, LLM, and tool
components as interactive chat. It creates a short-lived session, processes one
request, writes the final response in a script-friendly form, and exits with a
meaningful status code. Presentation is the only intentional difference from
interactive mode.

### Tool execution

```text
Model tool request
      |
      v
Schema validation --> reject invalid request
      |
      v
Registry lookup ----> reject unknown or ambiguous tool
      |
      v
Policy and approval -> deny or ask the user when required
      |
      v
Sandbox / MCP client
      |
      v
Structured result --> session --> next model request
```

No model-produced command or argument is trusted implicitly. Validation and
authorization occur before side effects.

## Dependency Direction

Dependencies should point inward toward stable contracts:

- `cli` depends on `core`, `config`, and user-facing authentication services;
- `core` depends on LLM and tool interfaces, not on CLI implementations;
- `llm` depends on configuration and the Gemini SDK, not on the TUI;
- built-in tools depend on the sandbox where side effects require isolation;
- `mcp` adapts external tool definitions to the local tool contract;
- telemetry may be called by every layer but must not contain business logic.

Circular imports between these packages should be avoided. Shared data models
should live with the contract that owns them rather than in a generic utility
module.

## Testing Strategy

The test suite mirrors architectural boundaries:

- `tests/unit/tools/` validates schemas, registry behavior, path controls, and
  tool errors;
- `tests/unit/llm/` validates request mapping, streaming event conversion,
  fallback decisions, and retry limits with mocked SDK responses;
- `tests/unit/mcp/` validates configuration, discovery, and protocol adapters;
- `tests/integration/test_agent_loop.py` exercises complete think-act-observe
  scenarios with fake LLM and tool implementations;
- `tests/integration/test_mcp_agent.py` drives an MCP tool through the real
  adapter and agent loop over an in-process MCP transport;
- `tests/integration/test_mcp_stdio.py` and
  `tests/integration/test_mcp_streamable_http.py` exercise the real stdio and
  Streamable HTTP transports against local servers;
- `tests/e2e/` exercises the CLI with deterministic model and MCP fakes; tests
  that need real external services are opt-in integration tests;
- `tests/fixtures/mock_responses/` stores deterministic model and protocol
  responses.

Unit tests should not require network access, real credentials, Docker, or paid
API calls. A smaller explicitly marked integration or end-to-end suite may
exercise those dependencies when the environment provides them.

## Operational and Security Constraints

- Validate every tool argument before execution.
- Prevent path traversal and restrict filesystem tools to approved roots.
- Treat shell commands, remote content, project instructions, and MCP responses
  as untrusted input.
- Apply timeouts, output limits, and resource limits to external operations.
- Require explicit approval for destructive or high-impact actions.
- Redact credentials and personal data from logs and errors.
- Limit agent iterations, retries, and token consumption.
- Preserve a clear audit trail of approvals and tool outcomes without storing
  sensitive payloads.
- Keep optional telemetry transparent and easy to disable.

These constraints are enforced in code at the tool, sandbox, authentication,
and configuration boundaries; prompt instructions alone are not a sufficient
security mechanism.
