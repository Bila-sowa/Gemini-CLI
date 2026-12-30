"""Safe built-in default values for all configuration options."""

from __future__ import annotations

from gemini_cli.config.roles import role_names

# Model defaults
DEFAULT_MODEL: str = "gemini-3.8-flash"
# Google Generative Language endpoint. It is the default provider when the API
# key does not identify a different provider; GEMINI_BASE_URL can override it.
DEFAULT_BASE_URL: str = "https://generativelanguage.googleapis.com"
DEFAULT_REQUEST_TIMEOUT_MS: int = 60_000
DEFAULT_RETRY_ATTEMPTS: int = 3

# Conversation limits
DEFAULT_MAX_HISTORY_TURNS: int = 20
DEFAULT_MAX_INPUT_CHARS: int = 32_000
DEFAULT_MAX_AGENT_ITERATIONS: int = 25
DEFAULT_MAX_OUTPUT_TOKENS: int = 8_192

# Filesystem safety
DEFAULT_ALLOWED_EXTENSIONS: tuple[str, ...] = (
    ".py",
    ".md",
    ".txt",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".cfg",
    ".ini",
    ".sh",
    ".bash",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".sql",
    ".csv",
    ".xml",
    ".env.example",
)
DEFAULT_MAX_FILE_SIZE_BYTES: int = 1_048_576  # 1 MB

# Shell execution
DEFAULT_SHELL_TIMEOUT_SECONDS: int = 300
DEFAULT_SHELL_MAX_OUTPUT_BYTES: int = 524_288  # 512 KB

# Project context
PROJECT_INSTRUCTION_FILES: tuple[str, ...] = ("GEMINI.md", "AGENTS.md", "AGENT.md")

# Telemetry
DEFAULT_TELEMETRY_ENABLED: bool = False

# Roles are defined by the role catalog in ``config.roles``.
DEFAULT_ROLE: str = "basic"
AVAILABLE_ROLES: tuple[str, ...] = role_names()

# Thinking levels. ``auto`` omits the provider-specific thinking configuration,
# so the model keeps its own default. The remaining values are sent only to
# models that advertise support for them.
AUTO_THINKING_LEVEL: str = "auto"
THINKING_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high")
AVAILABLE_THINKING_LEVELS: tuple[str, ...] = (AUTO_THINKING_LEVEL, *THINKING_LEVELS)
DEFAULT_THINKING_LEVEL: str = AUTO_THINKING_LEVEL

# Terminal themes
DEFAULT_THEME_NAME: str = "dark"
AVAILABLE_THEMES: tuple[str, ...] = ("dark", "light")

# Statistics
DEFAULT_STATS_ENABLED: bool = True

# Model Context Protocol
DEFAULT_MCP_ENABLED: bool = True
DEFAULT_MCP_CALL_TIMEOUT_SECONDS: int = 30
DEFAULT_MCP_STARTUP_TIMEOUT_SECONDS: int = 10
DEFAULT_MCP_MAX_OUTPUT_BYTES: int = 524_288  # 512 KB
DEFAULT_MCP_MAX_TOOLS_PER_SERVER: int = 200

# Config file paths
GLOBAL_CONFIG_DIR_NAME: str = ".gemini-cli"
GLOBAL_CONFIG_FILE_NAME: str = "config.toml"
GLOBAL_MCP_CONFIG_FILE_NAME: str = "mcp.toml"
PROJECT_CONFIG_FILE_NAME: str = ".gemini-cli.toml"
