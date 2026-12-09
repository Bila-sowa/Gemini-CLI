# Model Context Protocol (MCP)

Gemini CLI can use tools exposed by external MCP servers. MCP tools are adapted
to the same `BaseTool` contract as built-in tools, so they pass through the same
schema validation, approval policy, timeout handling, and result conversion.

## Transports

The integration supports:

- **stdio** — the CLI starts a local executable and speaks MCP over stdin and
  stdout. The command is executed directly, never through a shell.
- **SSE** — the CLI connects to an HTTP(S) Server-Sent Events endpoint. Optional
  request headers can carry authentication.
- **streamable-http** — the CLI connects to the modern MCP HTTP transport.
  `http` is accepted as an alias in configuration and in `mcp add`.

## Configuration

MCP servers live in a user-owned file, by default:

```text
~/.gemini-cli/mcp.toml
```

Project configuration cannot define MCP servers. A stdio server is an arbitrary
command, so a checked-out repository must not be able to add one silently. Set
`GEMINI_MCP_CONFIG_PATH` to use a different file, or set
`GEMINI_MCP_ENABLED=false` to start the CLI without connecting to MCP servers.

The file is a TOML array of tables. A stdio example:

```toml
[[servers]]
name = "filesystem"
transport = "stdio"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "/absolute/project"]
env = { LOG_LEVEL = "info" }
enabled = true
timeout_seconds = 30.0
```

An SSE example:

```toml
[[servers]]
name = "remote"
transport = "sse"
url = "https://example.com/sse"
headers = { Authorization = "Bearer your-token" }
enabled = true
risk_level = "write"
```

A Streamable HTTP example using GitHub's hosted server:

```toml
[[servers]]
name = "github"
transport = "streamable-http"
url = "https://api.githubcopilot.com/mcp/"
headers = { Authorization = "Bearer github_pat_your_token" }
enabled = true
```

Add it from the CLI with the `http` alias:

```bash
gemini-cli-py mcp add github \
  --transport http \
  --url https://api.githubcopilot.com/mcp/ \
  --header "Authorization=Bearer github_pat_your_token"
```

Common fields:

| Field             | Meaning                                                                |
| ----------------- | ---------------------------------------------------------------------- |
| `name`            | Unique server name, used as a prefix when tool names conflict.         |
| `transport`       | `stdio`, `sse`, or `streamable-http` (`http` is an alias).             |
| `command` / `args`| Executable and arguments for stdio.                                    |
| `url`             | HTTP(S) endpoint for SSE or Streamable HTTP.                            |
| `env`             | Extra environment variables for a stdio server.                        |
| `headers`         | Extra HTTP request headers for a remote server.                        |
| `enabled`         | Skip a server at startup without deleting its entry.                   |
| `timeout_seconds` | Tool-call timeout for this server.                                     |
| `risk_level`      | Optional approval override: `read`, `write`, or `destructive`.        |

`mcp add` writes the file atomically with private permissions. It never prints
environment values or headers. `mcp list` shows the transport, enabled state,
and a target summary; it hides command arguments and URL query strings.

## Commands

```bash
gemini-cli-py mcp list
gemini-cli-py mcp list --probe
gemini-cli-py mcp add filesystem --command npx \
  --arg -y --arg @modelcontextprotocol/server-filesystem
gemini-cli-py mcp add remote --transport sse \
  --url https://example.com/sse --header Authorization="Bearer token"
gemini-cli-py mcp add github --transport http \
  --url https://api.githubcopilot.com/mcp/ \
  --header Authorization="Bearer github_pat_token"
gemini-cli-py mcp test filesystem
gemini-cli-py mcp remove filesystem
```

`mcp list` does not connect to servers. `--probe` and `mcp test` start or contact
the server and print its advertised tools.

## Approval and risk

MCP tools go through `ApprovalManager` exactly like built-in tools:

- MCP tools annotated with `readOnlyHint=true` are treated as reads and are
  auto-approved.
- Tools annotated with `destructiveHint=true` are destructive and always ask.
- Other tools default to writes; interactive sessions ask, and the non-interactive
  `run` command denies them because it has no approval callback.
- A server-level `risk_level` overrides annotation-based classification.

An unknown risk value is treated as destructive by the approval layer.

## Timeout and output limits

- Startup is bounded by `GEMINI_MCP_STARTUP_TIMEOUT_SECONDS` (default 10).
- One tool call is bounded by the server's `timeout_seconds`, which defaults to
  30 seconds.
- A timed-out call returns a failed `ToolResult` and closes the connection,
  because the server's state is no longer known to be usable.
- Text output is capped at `GEMINI_MCP_MAX_OUTPUT_BYTES` (default 512 KiB) and
  marked as truncated in metadata.
- Only `GEMINI_MCP_MAX_TOOLS_PER_SERVER` tools are registered from one server;
  the rest are ignored with a warning.

## Security notes

- MCP server output is untrusted. It is returned as a tool observation, never
  inserted into the system prompt.
- Tool descriptions and input schemas are untrusted metadata. They are bounded
  in length before being exported to the model.
- Server stderr is logged at debug level and still passes through the
  application's secret-redaction filter. Configuration values are never logged.
- Remote URLs reject embedded credentials, non-HTTP(S) schemes, and fragments.
  Authenticate with headers instead. Streamable HTTP follows redirects only
  within the endpoint's origin.
- A failed server does not abort startup. The CLI keeps its built-in tools and
  reports the failure through logs and `mcp list --probe`.
